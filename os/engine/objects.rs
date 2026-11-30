// SPDX-License-Identifier: MIT
//! Allocation-free model ownership; the caller serializes core entry.
use crate::memory::state::prefix::Reservation as PrefixReservation;
pub use crate::memory::state::prefix::{PrefixPublish, PrefixReceipt, PrefixRestore, PrefixStats};
use crate::memory::table::Table;
pub use crate::resources::{ExecutionError as Error, ExecutionResult as Result, Work};
/// Image lifecycle, published by the call that proves each stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageState {
    /// Built with an identity and envelope, not yet checked.
    Candidate,
    /// `validate` accepted it; the only state an Instance loads.
    Validated,
    /// Owned by a loaded Instance; a second load must not claim it.
    Available,
    /// `validate` refused it; the Image is unusable from here.
    Rejected,
    /// Its Instance unloaded it; loading again starts from a fresh candidate.
    Retired,
}
/// Instance lifecycle. Admission, Steps and placement are legal only in
/// `Ready`; every transition below is published by the core, never by an owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstanceState {
    /// Built from an Image and registered, but no activation Step has fenced
    /// yet: the weights, initial state and channel that Requests need are not
    /// proven. dev: `native=None` with a null context is not a fenced
    /// activation, so an Instance in this state admits nothing.
    Activating,
    /// An activation or placement Step fenced: admission, Steps and placement
    /// are legal.
    Ready,
    /// Admission is closed; the last acknowledged Request publishes `Drained`.
    Quiescing,
    /// No Request is live; `retire`, `retain` and `park` are legal here.
    Drained,
    /// A fence reported failure or uncertainty; only inspection is legal.
    Failed,
    /// The engine unloaded the Image; `reload` is the only way back.
    Retired,
    /// Parked with its memory and channels intact; `activate` or
    /// `begin_restore` resumes it.
    Retained,
    /// An activation, placement or restore Step owns the move into service.
    Restoring,
    /// A placement Step is posting the device copy out; `poll_placement`
    /// completes it.
    Parking,
}
/// Completion view of an activation Step; no dependency on a particular device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationState {
    /// Posted or not yet posted; its fences have not retired.
    Pending,
    /// Every fence retired and the device copy is in service.
    Complete,
    /// The Step ended without completing, and nothing owns its objects.
    Cancelled,
    /// The device reported this Error; the Step's objects are quarantined.
    Failed(Error),
    /// A fence never retired in time; the objects are out of service until a
    /// later Step re-initialises them.
    Quarantined,
}
/// Implementations retain every accepted DMA until their completion fence.
/// The owner builds the graph from this Instance's admitted Image layout.
pub trait ActivationStep {
    /// The device's id for this Step; zero means no Step was posted.
    fn activation_id(&self) -> u64;
    /// True when the Step carried no batch row, the only shape activation
    /// accepts.
    fn activation_batch_empty(&self) -> bool;
    /// The Step's completion state; `Pending` until its fences retire.
    fn activation_state(&self) -> ActivationState;
}
/// Per-Request progress; the owning Instance is the only writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestState {
    /// Reserved and holding a slot, before any prompt token is dispatched.
    Admitted,
    /// A pending prefix transfer owns the admission; no Work may be posted.
    Restoring,
    /// Prompt tokens are being consumed in fenced Steps.
    Prefill,
    /// The prompt is consumed; Steps emit one token at a time.
    Decode,
    /// The output is written and waits on `acknowledge`.
    Completing,
    /// Every output was acknowledged; the reservation waits on transport
    /// release.
    Done,
    /// Cancellation was requested; device fences still own the reservation.
    Cancelling,
    /// Cancellation is retiring queued Work that never reached a device.
    Draining,
    /// Cancellation is fenced; the next `acknowledge` releases the reservation.
    Cancelled,
    /// A fence outcome was uncertain; the slot is never served again.
    Quarantined,
}
/// Which half of a Request a Step serves; a Step carries exactly one phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Phase {
    /// Consume prompt tokens; `Work::count` is the row's prompt width.
    #[default]
    Prefill,
    /// Emit one token for a Request whose prompt is already consumed.
    Decode,
}
/// Order in which `submit_step` takes the eligible Requests of a Step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Slot order from the rotation cursor; deadlines are ignored.
    RoundRobin,
    /// Earliest deadline first, with the deadline refreshed per token.
    Deadline,
    /// The same ordering as `round-robin`, with the Image's RAM tier reading the
    /// round's own entries in order instead of the mechanism's random draw.
    /// The tier holds a slot's clock, so a scan that follows the walk's
    /// order evicts the coldest key rather than a random one; the two-model
    /// scene posts this name to compare the two.
    Lru,
}
impl Policy {
    /// The policy's name, as the control port and the logs report it.
    pub const fn name(self) -> &'static core::ffi::CStr {
        match self {
            Self::RoundRobin => c"round-robin",
            Self::Deadline => c"deadline",
            Self::Lru => c"lru",
        }
    }
    /// The placement table this policy writes for the model's mechanism
    /// (design.md: "Policies produce tables ... the mechanism only reads
    /// it"). The control port reports it as the run's record.
    ///
    /// Every policy lets the owner run a Step's prompt rows on the prefill
    /// round when the Step's shape calls for it (`policy::prompt_round`:
    /// one prompt, no decodes, longer than the window); the owner reads the
    /// bit for each Step (quote 377: "走 prefill 还是 window，由 owner 每个
    /// Step 选").
    ///
    /// Every policy keeps the Image's captured PCIe share (Strata's
    /// `pcie_num`, `docs/algorithms.md` F4) and Strata's route tail skip at
    /// its default rank, 7
    /// (`docs/algorithms.md` F5; quote 386: "strate 之类的算法必须基本上一直").
    ///
    /// Every policy lets the profile's ranked RAM seed keep a quarter of the
    /// pool (`policy::RAM_KEEP`, reasoned there; `docs/algorithms.md` F3).
    pub const fn placement(self) -> crate::engine::policy::Placement {
        crate::engine::policy::Placement {
            lru: matches!(self, Self::Lru),
            pcie_num: None,
            pcie_auto: None,
            prefill: true,
            tail_skip: 7,
            ram_keep: crate::engine::policy::RAM_KEEP,
        }
    }
    /// Whether any policy this build runs lets the owner pick a model's
    /// prefill template for a Step. A model sizes that template's arena
    /// only then: `set_policy` may switch an Instance to such a policy
    /// between Steps, and the arena must already be there.
    pub const fn any_prefill() -> bool {
        Self::RoundRobin.placement().prefill
            || Self::Deadline.placement().prefill
            || Self::Lru.placement().prefill
    }
    /// The policy a control request names, or `None` for one this build does
    /// not run. Only names that exist above are accepted: a name accepted and
    /// then ignored would be recorded in a results line as a policy the run
    /// did not use.
    pub fn named(text: &[u8]) -> Option<Self> {
        match text {
            b"round-robin" | b"round_robin" => Some(Self::RoundRobin),
            b"deadline" => Some(Self::Deadline),
            b"lru" => Some(Self::Lru),
            _ => None,
        }
    }
}
/// What an Image claims to be: two 32-byte digests plus the catalogue,
/// platform and adapter words. `Image::validate` accepts only an exact match,
/// and `layout` is the catalogue key a loaded Image is keyed by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    pub weights: [u8; 32],
    pub code: [u8; 32],
    pub layout: u64,
    pub platform: u64,
    pub adapter: u64,
}
/// One Request's reservation, as the C engine rounded it: a u32 prompt token
/// and a u32 KV-cell index per sequence token, to the actual RAM page.
pub const REQUEST_BYTES: u64 = 4096;
/// Capacity an Image declares: byte ceilings for host and device, the weights
/// those already hold, the per-Request charge, and the prompt, output,
/// sequence, vocabulary, batch and prefill-row limits admission checks.
#[derive(Clone, Copy, Debug)]
pub struct Envelope {
    pub host: u64,
    pub device: u64,
    pub weights_host: u64,
    pub weights_device: u64,
    pub request_host: u64,
    pub request_device: u64,
    pub max_prompt: u32,
    pub max_output: u32,
    pub max_sequence: u32,
    pub vocab: u32,
    pub max_batch: usize,
    pub prefill_quantum: u32,
}
impl Envelope {
    /// The Instance envelope an Image declares, for a model whose bytes the
    /// runtime holds. `weights` is what the model's own weights occupy in
    /// each tier; a Request reserves `REQUEST_BYTES` per declared batch slot.
    /// The C engine read exactly these words from the loaded source; here they
    /// come from the Image header, so no context has to be asked.
    pub fn declared(image: &crate::image::Envelope, weights: u64) -> Result<Self> {
        let request = align(
            u64::from(image.sequence)
                .checked_mul(8)
                .ok_or(Error::Capacity)?,
            REQUEST_BYTES,
        )?;
        let host = weights
            .checked_add(
                request
                    .checked_mul(u64::from(image.batch))
                    .ok_or(Error::Capacity)?,
            )
            .ok_or(Error::Capacity)?;
        Ok(Self {
            host,
            device: weights,
            weights_host: weights,
            weights_device: weights,
            request_host: request,
            request_device: 0,
            // A prompt may span fenced Steps; rows bound each Step, not
            // admission, so the declared prompt is one short of the sequence.
            max_prompt: image.sequence.saturating_sub(1),
            max_output: if image.output != 0 {
                image.output
            } else {
                image.sequence.saturating_sub(1)
            },
            max_sequence: image.sequence,
            vocab: image.vocab,
            max_batch: image.batch as usize,
            prefill_quantum: image.rows,
        })
    }
}
/// Round up to a power-of-two alignment.
fn align(value: u64, to: u64) -> Result<u64> {
    value
        .checked_add(to - 1)
        .map(|n| n & !(to - 1))
        .ok_or(Error::Capacity)
}
/// One model generation: what it claims to be, the envelope it may use, its
/// representation and its directory name. One loaded Instance owns it.
pub struct Image {
    identity: Identity,
    bounds: Envelope,
    /// Whether this Image publishes a KV prefix. A native Image keeps its
    /// state in KV pages and does; a graph Image keeps a running bank per slot
    /// and restores none (the model's own `restore`), so it serializes no Step
    /// for one. Fixed when the Image is named, like the rest of its identity.
    publishes_prefix: bool,
    /// The model's own name, at most 255 bytes, as the Image directory
    /// spells it. A typed Instance is named from here, not from a context.
    name: [u8; 256],
    state: ImageState,
}
impl Image {
    /// An unchecked Image with the given identity and envelope; only `validate`
    /// may move it on, and only a validated Image may be loaded.
    pub fn candidate(identity: Identity, bounds: Envelope) -> Self {
        Self {
            identity,
            bounds,
            publishes_prefix: true,
            name: [0; 256],
            state: ImageState::Candidate,
        }
    }
    /// An Image whose envelope and identity come from its own header, never
    /// from a live context. `weights` is what the model's weights occupy in
    /// each tier; the caller knows it from the parsed model.
    ///
    /// A native and a graph Image name themselves the same way - catalogue
    /// key, Image bytes, depth, vocabulary in the weights word; family,
    /// program banks, sequence and rows in the code word - so they differ
    /// only in `publishes_prefix`, and a native and a graph Image can never
    /// satisfy each other's expected identity.
    pub fn from_header(
        header: &crate::image::Header,
        weights: u64,
        publishes_prefix: bool,
    ) -> Result<Self> {
        let envelope = crate::image::Envelope {
            key: header.key,
            bytes: header.bytes,
            layers: header.layers,
            hidden: header.hidden,
            kv_heads: header.kv_heads,
            vocab: header.vocab,
            family: header.family,
            programs: header.programs,
            sequence: header.sequence,
            output: header.output,
            batch: header.batch,
            rows: header.rows,
        };
        Self::declared(&envelope, weights, publishes_prefix)
    }
    /// A native Image from the header its own envelope decodes to.
    pub fn native(header: &crate::image::Envelope, weights: u64) -> Result<Self> {
        Self::declared(header, weights, true)
    }
    /// A graph Image, whose rows are the capture's, from its header.
    pub fn graph(header: &crate::image::Header, weights: u64) -> Result<Self> {
        Self::from_header(header, weights, false)
    }
    /// The same Image from an envelope already held: a native Image's
    /// decoded header, before its directory is parsed.
    pub fn declared(
        envelope: &crate::image::Envelope,
        weights: u64,
        publishes_prefix: bool,
    ) -> Result<Self> {
        let bounds = Envelope::declared(envelope, weights)?;
        // The catalogue key names the Image. Disk length and geometry are
        // additional admitted fields, never a size-based substitute for it.
        if envelope.key == 0 || envelope.bytes == 0 {
            return Err(Error::Invalid);
        }
        let mut layout = [0u8; 32];
        for (i, word) in [
            envelope.key,
            envelope.bytes,
            u64::from(envelope.layers),
            u64::from(envelope.vocab),
        ]
        .iter()
        .enumerate()
        {
            layout[i * 8..i * 8 + 8].copy_from_slice(&word.to_le_bytes());
        }
        let mut code = [0u8; 32];
        for (i, word) in [
            u64::from(envelope.family),
            u64::from(envelope.programs),
            u64::from(envelope.sequence),
            u64::from(envelope.rows),
        ]
        .iter()
        .enumerate()
        {
            code[i * 8..i * 8 + 8].copy_from_slice(&word.to_le_bytes());
        }
        let mut image = Self::candidate(
            Identity {
                weights: layout,
                code,
                layout: envelope.key,
                platform: 120,
                adapter: 3,
            },
            bounds,
        );
        image.publishes_prefix = publishes_prefix;
        Ok(image)
    }
    /// Check the Image against the caller's expected identity and against its own
    /// envelope, then publish `Validated`. An identity mismatch, a zero limit, a
    /// prompt wider than the sequence, or weights charged beyond a tier's ceiling
    /// publishes `Rejected` and fails. Only a `Candidate` may be validated.
    pub fn validate(&mut self, expected: Identity) -> Result<()> {
        if self.state != ImageState::Candidate {
            return Err(Error::State);
        }
        let b = self.bounds;
        if self.identity != expected
            || b.vocab == 0
            || b.max_prompt == 0
            || b.max_output == 0
            || b.max_sequence < b.max_prompt
            || b.prefill_quantum == 0
            || b.max_batch == 0
            || b.max_batch > u32::MAX as usize
            || b.weights_host > b.host
            || b.weights_device > b.device
        {
            self.state = ImageState::Rejected;
            return Err(Error::Invalid);
        }
        self.state = ImageState::Validated;
        Ok(())
    }
    /// The Image's lifecycle state.
    pub fn state(&self) -> ImageState {
        self.state
    }
    /// The identity the Image was built with; `validate` compares callers to it.
    pub fn identity(&self) -> Identity {
        self.identity
    }
    /// The envelope admission is checked against; it stays readable after
    /// retirement.
    pub fn bounds(&self) -> Envelope {
        self.bounds
    }
    /// Whether this Image publishes a KV prefix, fixed when it was named.
    pub fn publishes_prefix(&self) -> bool {
        self.publishes_prefix
    }
    /// The model's name, copied from the Image directory at load and held for
    /// the Instance's whole life, so retirement keeps it readable.
    pub fn name(&self) -> [u8; 256] {
        self.name
    }
    /// Record the name the Image directory spells. Rejects an empty name or
    /// one that fills the buffer, the same two cases the C name read rejected.
    pub fn named(mut self, name: &[u8]) -> Result<Self> {
        if name.is_empty() || name.len() >= self.name.len() {
            return Err(Error::Invalid);
        }
        self.name[..name.len()].copy_from_slice(name);
        Ok(self)
    }
}
pub use crate::resources::Handle;
/// One admission request: the session and Request id it belongs to, the output
/// tokens it wants, and the deadline it starts with plus the interval each
/// acknowledged token adds.
#[derive(Clone, Copy, Debug)]
pub struct Admission {
    pub session: u64,
    pub sharing_scope: u64,
    pub request: u32,
    pub output: u32,
    pub first_deadline: u64,
    pub token_interval: u64,
}
/// One fenced row of a Step. `terminal` marks the Request's last output;
/// `cancelled` marks a cancellation, which carries no token.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Event {
    pub handle: Handle,
    pub request: u32,
    pub session: u64,
    pub token: u32,
    pub sequence: u32,
    pub terminal: bool,
    pub cancelled: bool,
}
/// Instance-private engine. Engines publish once, then poll the fence.
/// Failed reserve/load must roll back or quarantine inside the engine; uncertain
/// execution/release causes core to retain the reservation and stop admission.
pub trait Engine {
    /// Dynamic providers select model-proved committed prefixes from actual
    /// available byte budget, without a fixed captured token length.
    fn dynamic_prefix(&self) -> bool {
        false
    }
    /// Read-only model preference for a new cache split; existing Snapshot
    /// validity and restore support are independent of this scheduling hint.
    fn preferred_prefix_tokens(&self, _position: u32, maximum: u32) -> Result<Option<u32>> {
        Ok(Some(maximum))
    }
    /// The placement table the Instance's policy writes; a mechanism that
    /// owns a cache reads it between Steps, one that does not ignores it.
    fn set_placement(&mut self, _table: crate::engine::policy::Placement) {}
    /// Borrowed Image-declared dictionaries for the between-Step policy hook.
    fn join_policy(&self) -> Option<crate::model::join::Bank<'_>> {
        None
    }
    fn join_source(&self, _layer: u32, _key: u32) -> Result<crate::model::join::Eligibility> {
        Err(Error::Invalid)
    }
    fn access_view(
        &self,
        _address: u64,
        _bytes: u64,
    ) -> Result<Option<crate::memory::access::StateView<'_>>> {
        Ok(None)
    }
    /// Borrowed per-view counter inputs for a between-Step policy hook.
    /// The model retains the charged rows; an observation grants no source
    /// ownership or current placement, and keeps its Object/version/epoch.
    fn state_counts(&self) -> Option<crate::memory::access::StateCounters<'_>> {
        None
    }
    /// What the model's placement mechanism counted, read by the placement
    /// policy between Steps (`policy::PlacementState::observe`).
    fn placement_counters(&self) -> Option<crate::engine::policy::Counters> {
        None
    }
    /// The adaptive tier's swap table the placement policy writes.
    fn swap_table(&self) -> Option<&dyn crate::engine::policy::SwapTable> {
        None
    }
    /// The draft table the draft policy reads and writes between Steps.
    fn draft_table(&mut self) -> Option<&mut dyn crate::engine::policy::DraftTable> {
        None
    }
    /// Actual/reserved provider host storage, included in admission accounting.
    fn prefix_host_bytes(&self) -> u64 {
        0
    }
    /// Total storage headroom after ordinary live Request/weight charges.
    fn set_prefix_budget(&mut self, _bytes: u64) {}
    /// Cancel publication, then poll its original transfer through drainage.
    fn cancel_prefix_publish(&mut self, _ticket: u64) -> Result<()> {
        Ok(())
    }
    /// # Safety
    /// Private initialized Work storage, retained through every accepted Task,
    /// including quarantine. The adapter owns its writes until that Task fences.
    unsafe fn bind_batch_storage(&mut self, _storage: *mut Work, _capacity: usize) {}
    /// Load the Image's weights and initial state. The Instance is not ready
    /// until an activation Step fences.
    fn load(&mut self, image: &Image) -> Result<()>;
    /// Own one Request's prompt and output budget. A failure must leave no
    /// engine state behind.
    fn reserve(&mut self, work: Work, prompt: &[u32], output: u32) -> Result<()>;
    /// Prompt tokens a just reserved Request's model already holds, from a
    /// conversation it kept (Flash's turn checkpoint): the Request starts
    /// past them, as after a prefix restore. 0 for none.
    fn resumed(&self, work: Work) -> u32 {
        let _ = work;
        0
    }
    /// Metadata-only planning, before submission. Return a supported nonzero
    /// quantum at most requested. Fixed-quantum engines reject a different
    /// request; engines that support chunking implement replanning.
    fn prefill_quantum(&mut self, requested: u32, initial: u32, _work: &[Work]) -> Result<u32> {
        if requested != initial {
            return Err(Error::Invalid);
        }
        Ok(initial)
    }
    /// Post a Step; `true` means the output is already complete.
    fn submit_batch(
        &mut self,
        _instance: u64,
        _live: u32,
        _phase: Phase,
        _work: &[Work],
        _output: &mut [u32],
        _ready: &mut [crate::engine::policy::batch::ReadyRequest],
    ) -> Result<bool>;
    /// A Prefill Step may also carry decode-ready Requests, one row each,
    /// whose Work has position >= count and the last emitted token. Decode rows
    /// precede prompt rows, and both share the Image batch bound. Engines
    /// without this keep separate, alternating prefill and decode Steps.
    fn mixed_steps(&self) -> bool {
        false
    }
    /// The device channel this engine's Steps run on, or -1 when its Step may
    /// take the captured path. The owner ranks posts by it.
    fn channel(&self) -> i32 {
        -1
    }
    /// Nanoseconds the device reported it was busy with the last Op it fenced.
    /// 0 means it reported none, which is not the same as idle.
    fn device_busy_ns(&self) -> u64 {
        0
    }
    /// Poll a posted Step; `Ok(false)` while it runs. The default has no posted
    /// Step, so it fails.
    fn poll_batch(&mut self, _output: &mut [u32]) -> Result<bool> {
        Err(Error::State)
    }
    /// Read the next token for one already committed input (count = 1).
    /// This posts no work and creates no new completion or state publication.
    fn committed_output(&self, _work: Work) -> Result<Option<u32>> {
        Ok(None)
    }
    /// Retire a Request's reservation; only after every output was acknowledged.
    fn release(&mut self, work: Work) -> Result<()>;
    /// Drop the Image's weights and channel; the caller has released every
    /// Request.
    fn unload(&mut self) -> Result<()>;
    /// Owner-issued empty-batch placement Step. Accepted moves remain owned
    /// until poll reports every copy and mapping fence, even on failure.
    fn post_placement(&mut self, _resident: bool) -> Result<u64> {
        Err(Error::State)
    }
    /// Poll the ticket `post_placement` returned; `Ok(false)` while copies and
    /// mappings are outstanding.
    fn poll_placement(&mut self, _ticket: u64) -> Result<bool> {
        Err(Error::State)
    }

    /// Reserve already owns the prompt. A provider retaining a key must use
    /// that owned copy or independent budgeted storage, never this call's slice.
    /// Pending tickets own the Image generation, destination and source lease.
    /// Miss guarantees a valid version-zero destination. Errors are uncertain
    /// and retain the Request; they never mean a cache miss.
    fn start_prefix_restore(
        &mut self,
        _work: Work,
        _prompt: &[u32],
        _scope: u64,
    ) -> Result<PrefixRestore> {
        Ok(PrefixRestore::Miss)
    }
    /// Pending must echo the exact nonzero ticket. Terminal receipts retire
    /// every data and mapping borrow before Core can dispatch this Request.
    /// A provider restoring its exclusive session bank also holds that bank's
    /// Step writer. Providers with independent destination banks leave this false.
    fn prefix_restore_serializes_steps(&self) -> bool {
        false
    }
    fn poll_prefix_restore(&mut self, _ticket: u64) -> Result<PrefixRestore> {
        Err(Error::State)
    }
    /// Cancellation requests retirement, not completion. Core keeps polling
    /// and retains every Request reservation until a terminal receipt.
    fn cancel_prefix_restore(&mut self, _ticket: u64) -> Result<()> {
        Err(Error::State)
    }

    /// Hide matching keys without releasing backing borrowed by old readers.
    fn invalidate_prefix(&mut self) -> Result<()> {
        Ok(())
    }

    /// Called once after the producing Step fenced. Pending retains the full
    /// Step, output and Request reservations until the exact terminal receipt.
    /// Skipped leaves any old key/backing intact. Errors retain and quarantine.
    fn start_prefix_publish(&mut self, _work: Work, _scope: u64) -> Result<PrefixPublish> {
        Ok(PrefixPublish::Skipped)
    }
    /// Echo the exact nonzero ticket while pending. Only Published/Skipped
    /// retire all source-bank, snapshot, data and mapping borrows. Cancellation
    /// drains this publication before the Request can be acknowledged.
    fn poll_prefix_publish(&mut self, _ticket: u64) -> Result<PrefixPublish> {
        Err(Error::State)
    }
}
#[derive(Clone, Copy)]
struct Request {
    cacheable: bool,
    restoring: Option<u64>,
    /// The transport is done, but this Flight's snapshot still reads state.
    retire_after_publish: Option<u64>,
    admission: Admission,
    handle: Handle,
    state: RequestState,
    prompt: u32,
    position: u32,
    token: u32,
    sequence: u32,
    deadline: u64,
}
impl Request {
    fn work(&self) -> Work {
        Work {
            handle: self.handle,
            request: self.admission.request,
            position: self.position,
            token: self.token,
            count: self.prompt,
        }
    }
}
/// Instance lifetime counters. `host` and `device` are the bytes charged now,
/// `live` the Requests holding a reservation, `admitted`/`released`/`peak` the
/// count history, and `steps` the device rows run.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct Accounting {
    pub live: u64,
    pub host: u64,
    pub device: u64,
    pub admitted: u64,
    pub released: u64,
    pub peak: u64,
    pub steps: u64,
}
#[derive(Clone, Copy)]
struct Flight {
    phase: Phase,
    first: usize,
    count: usize,
    complete: bool,
    prefill_quantum: u32,
    publish_cursor: usize,
    publish_ticket: Option<u64>,
    /// Whether the Step's events went out at its compute fence, before
    /// its prompt checkpoints landed.
    answered: bool,
}
/// Owner-selected limits for the NEXT round; changing them cannot mutate a
/// posted Step or its progress. Image bounds limit capacity, not serving policy.
#[derive(Clone, Copy, Debug)]
pub struct StepBudget {
    pub prefill_tokens: u32,
    pub prefill_batch: usize,
    pub decode_batch: usize,
}
/// How many admitted Requests are ready to prefill and how many to decode; a
/// Request is counted in exactly one of the two fields.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct ReadyWork {
    pub prefill: u32,
    pub decode: u32,
}
const EMPTY_WORK: Work = Work {
    handle: Handle {
        slot: 0,
        generation: 0,
    },
    request: 0,
    position: 0,
    token: 0,
    count: 0,
};
/// Exact instance metadata footprint, derived from its admitted Image envelope.
/// Queued requests use physical request capacity; max_batch limits dispatch.
#[derive(Clone, Copy)]
pub struct InstanceWorkspaceLayout {
    pub bytes: usize,
    pub slots: usize,
    requests: usize,
    generations: usize,
    batch: usize,
    output: usize,
    ready: usize,
    events: usize,
    posted: usize,
}
impl InstanceWorkspaceLayout {
    /// The slot count and byte offsets an Instance needs for this Image. Capacity
    /// is the smaller of the two tiers' per-Request limits, or the Image's declared
    /// batch when neither tier charges per Request.
    pub fn for_image(image: &Image) -> Result<Self> {
        let b = image.bounds();
        let available = |bytes: u64, weights: u64, each: u64| -> Result<Option<u64>> {
            let free = bytes.checked_sub(weights).ok_or(Error::Invalid)?;
            Ok(if each == 0 { None } else { Some(free / each) })
        };
        let count = match (
            available(b.host, b.weights_host, b.request_host)?,
            available(b.device, b.weights_device, b.request_device)?,
        ) {
            (Some(a), Some(b)) => a.min(b),
            (Some(n), None) | (None, Some(n)) => n,
            // With no per-request bytes, the explicit Image batch envelope is
            // the only declared finite request capacity. No compiled default.
            (None, None) => b.max_batch as u64,
        };
        if count > u32::MAX as u64 {
            return Err(Error::Capacity);
        }
        let slots = usize::try_from(count).map_err(|_| Error::Capacity)?;
        let mut bytes = 0;
        fn array<T>(end: &mut usize, count: usize) -> Result<usize> {
            let align = core::mem::align_of::<T>();
            let start = end.checked_add(align - 1).ok_or(Error::Capacity)? & !(align - 1);
            *end = start
                .checked_add(
                    count
                        .checked_mul(core::mem::size_of::<T>())
                        .ok_or(Error::Capacity)?,
                )
                .ok_or(Error::Capacity)?;
            if *end > isize::MAX as usize {
                return Err(Error::Capacity);
            }
            Ok(start)
        }
        let requests = array::<Option<Request>>(&mut bytes, slots)?;
        let generations = array::<u32>(&mut bytes, slots)?;
        let batch = array::<Work>(&mut bytes, slots)?;
        let output = array::<u32>(&mut bytes, slots)?;
        let ready = array::<crate::engine::policy::batch::ReadyRequest>(&mut bytes, slots)?;
        let events = array::<Option<Event>>(&mut bytes, slots)?;
        let posted = array::<Work>(&mut bytes, slots)?;
        Ok(Self {
            bytes: bytes.max(core::mem::align_of::<Option<Request>>()),
            slots,
            requests,
            generations,
            batch,
            output,
            ready,
            events,
            posted,
        })
    }
}
/// Tables live in an explicitly retained Object; the registry frees that Object
/// only after Instance retirement/destruction and every accepted Task fence.
pub struct InstanceWorkspace {
    requests: Table<Option<Request>>,
    generations: Table<u32>,
    batch: Table<Work>,
    output: Table<u32>,
    ready: Table<crate::engine::policy::batch::ReadyRequest>,
    events: Table<Option<Event>>,
    posted: Table<Work>,
    slots: usize,
}
impl InstanceWorkspace {
    /// # Safety
    /// Exclusive charged storage, disjoint from Image/Instance and all operands.
    /// Keep it fixed and owned through destruction, including quarantine.
    pub unsafe fn bind(image: &Image, raw: *mut u8, bytes: usize) -> Result<Self> {
        let l = InstanceWorkspaceLayout::for_image(image)?;
        if raw.is_null()
            || (raw as usize) % core::mem::align_of::<Option<Request>>() != 0
            || bytes < l.bytes
            || (raw as usize).checked_add(bytes).is_none()
        {
            return Err(Error::Capacity);
        }
        unsafe fn initialize<T: Copy>(
            raw: *mut u8,
            offset: usize,
            count: usize,
            value: T,
        ) -> Table<T> {
            let p = raw.add(offset).cast::<T>();
            for i in 0..count {
                p.add(i).write(value);
            }
            Table::from_raw_parts(p, count)
        }
        Ok(Self {
            requests: initialize(raw, l.requests, l.slots, None),
            generations: initialize(raw, l.generations, l.slots, 0),
            batch: initialize(raw, l.batch, l.slots, EMPTY_WORK),
            output: initialize(raw, l.output, l.slots, u32::MAX),
            ready: initialize(
                raw,
                l.ready,
                l.slots,
                crate::engine::policy::batch::ReadyRequest::default(),
            ),
            events: initialize(raw, l.events, l.slots, None),
            posted: initialize(raw, l.posted, l.slots, EMPTY_WORK),
            slots: l.slots,
        })
    }
}

/// One loaded image generation, owning the engine and all request resources.
pub struct Instance<E: Engine> {
    instance: u64,
    image: Image,
    pub(crate) engine: E,
    state: InstanceState,
    policy: Policy,
    /// What the owner has measured of this Instance's Steps. Empty means
    /// nothing is measured yet, so no route is chosen.
    pub(crate) costs: crate::engine::policy::Costs,
    /// The placement policy's state between Steps and the table it last
    /// wrote (`policy::PlacementState`).
    placement: crate::engine::policy::PlacementState,
    kv_pending: Option<crate::memory::access::Usage>,
    kv_usage: Option<crate::memory::access::Usage>,
    /// Its row in the KV hot/cold table (`policy::kv`): the heat its
    /// published KV observations add up to, decayed by owner time.
    kv_heat: crate::engine::policy::kv::Heat,
    state_pending: Option<crate::memory::access::StateUsage>,
    state_usage: Option<crate::memory::access::StateUsage>,
    /// Strata's draft policy for this Instance's decode windows
    /// (`policy::draft_round`).
    draft: crate::engine::policy::draft::DraftPolicy,
    /// The policy object the control port attached at run time
    /// (`policy::loaded`), if any. It replaces the compiled-in placement and
    /// draft rounds between Steps; nothing of it runs on a token path.
    attached: Option<alloc::boxed::Box<crate::engine::policy::loaded::Policy>>,
    requests: Table<Option<Request>>,
    generations: Table<u32>,
    cursor: usize,
    last_phase: Option<Phase>,
    /// When this Instance last had ready work, for the VRAM budget's park
    /// order (`policy::budget`); 0 until it has had any.
    last_active_ns: u64,
    /// Its last wake's owner-wall time from prepare through ready, the cost
    /// of waking it again for the VRAM budget's value; 0 until it has woken.
    wake_ns: u64,
    /// When that wake reached ready, and the Requests admitted by then: the
    /// window the VRAM budget counts its demand over.
    resident_since_ns: u64,
    admitted_at_wake: u64,
    /// Where its latest resident placement request stands in the order such
    /// requests were posted across Instances, for the wake order.
    placement_order: u64,
    /// The earliest deadline among the requests waiting for it while it is
    /// not Ready (0: none carries one), for the wake order; cleared when a
    /// wake is posted.
    waiting_deadline: u64,
    flight: Option<Flight>,
    gather_since: Option<u64>,
    budget: StepBudget,
    activation: Option<u64>,
    engine_activation: bool,
    batch: Table<Work>,
    output: Table<u32>,
    ready: Table<crate::engine::policy::batch::ReadyRequest>,
    events: Table<Option<Event>>,
    admission_cursor: usize,
    request_slots: usize,
    accounting: Accounting,
    pending_state_tokens: u64,
    /// The largest single waiting request's share of it.
    largest_pending_state_tokens: u64,
    /// Its short-Step baseline, from the owner-measured post-to-fence times
    /// of its Steps that emitted tokens (`observe`, `step_baseline`); 0 until
    /// one has.
    step_ns: u64,
    /// The demand of a KV growth nothing reclaimable could back
    /// (`refuse_state_demand`), until the server ends a request for it.
    state_refusal: u64,
    /// The most KV tokens its model lays out (`note_state_ceiling`); 0
    /// while none is known.
    state_ceiling: u64,
    prefix: Option<PrefixReservation>,
    prefix_charged: u64,
    prefix_ram_grant: Option<u64>,
    restored: PrefixStats,
    prefix_sources: [u64; 3],
}
impl<E: Engine> Instance<E> {
    /// Publish the existing failure transition with its entry point. This is
    /// a failure receipt, never a substitute for an activation/work fence.
    fn fail_at(&mut self, label: &[u8], error: Error) {
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        crate::log::note(
            label,
            &[
                (b"", self.image.identity().layout),
                (b" state=", self.state as u64),
                (b" live=", self.accounting.live),
                (b" ticket=", self.activation.unwrap_or(0)),
                (b" error=", error as u64),
                (b" now_ns=", unsafe {
                    crate::platform::envelope::role_now_ns()
                }),
            ],
        );
        let _ = (label, error);
        self.state = InstanceState::Failed;
    }

    /// Initialize persistent Instance storage without a batch-sized stack copy.
    ///
    /// # Safety
    /// `storage` must point to aligned, writable, uninitialized Self storage.
    /// The caller must exclude readers until this function returns success.
    pub unsafe fn load_into(
        storage: *mut Self,
        image: Image,
        mut engine: E,
        policy: Policy,
        workspace: InstanceWorkspace,
    ) -> Result<()> {
        if image.state != ImageState::Validated {
            return Err(Error::State);
        }
        if workspace.slots != InstanceWorkspaceLayout::for_image(&image)?.slots {
            return Err(Error::Invalid);
        }
        engine.load(&image)?;
        Self::loaded_into(storage, 1, image, engine, policy, workspace);
        Ok(())
    }
    /// Initialize after the owner has loaded the engine and retained any
    /// failed load separately. Storage is exclusive and Image is validated.
    pub(crate) unsafe fn loaded_into(
        storage: *mut Self,
        instance: u64,
        mut image: Image,
        mut engine: E,
        policy: Policy,
        mut workspace: InstanceWorkspace,
    ) {
        debug_assert!(instance != 0);
        debug_assert_eq!(image.state, ImageState::Validated);
        image.state = ImageState::Available;
        let accounting = Accounting {
            host: image.bounds.weights_host,
            device: image.bounds.weights_device,
            ..Accounting::default()
        };
        let b = image.bounds;
        let request_slots = workspace.slots;
        engine.bind_batch_storage(workspace.posted.as_mut_ptr(), workspace.slots);
        core::ptr::addr_of_mut!((*storage).instance).write(instance);
        core::ptr::addr_of_mut!((*storage).image).write(image);
        core::ptr::addr_of_mut!((*storage).engine).write(engine);
        // Registration is not readiness. The Instance admits nothing until an
        // activation Step has fenced: the C's ready publish followed the
        // weights, initial state and channel, and a typed Instance with no
        // channel yet is exactly what `Activating` records.
        core::ptr::addr_of_mut!((*storage).state).write(InstanceState::Activating);
        core::ptr::addr_of_mut!((*storage).policy).write(policy);
        core::ptr::addr_of_mut!((*storage).costs).write(crate::engine::policy::Costs::default());
        core::ptr::addr_of_mut!((*storage).placement).write(
            crate::engine::policy::PlacementState::new(policy.placement()),
        );
        core::ptr::addr_of_mut!((*storage).kv_pending).write(None);
        core::ptr::addr_of_mut!((*storage).kv_usage).write(None);
        core::ptr::addr_of_mut!((*storage).kv_heat).write(crate::engine::policy::kv::Heat::new());
        core::ptr::addr_of_mut!((*storage).state_pending).write(None);
        core::ptr::addr_of_mut!((*storage).state_usage).write(None);
        core::ptr::addr_of_mut!((*storage).draft).write(
            crate::engine::policy::draft::DraftPolicy::new(crate::engine::policy::draft::MAX_T),
        );
        core::ptr::addr_of_mut!((*storage).attached).write(None);
        core::ptr::addr_of_mut!((*storage).requests).write(workspace.requests);
        core::ptr::addr_of_mut!((*storage).generations).write(workspace.generations);
        core::ptr::addr_of_mut!((*storage).cursor).write(0);
        core::ptr::addr_of_mut!((*storage).last_phase).write(None);
        core::ptr::addr_of_mut!((*storage).last_active_ns).write(0);
        core::ptr::addr_of_mut!((*storage).wake_ns).write(0);
        core::ptr::addr_of_mut!((*storage).resident_since_ns).write(0);
        core::ptr::addr_of_mut!((*storage).admitted_at_wake).write(0);
        core::ptr::addr_of_mut!((*storage).placement_order).write(0);
        core::ptr::addr_of_mut!((*storage).waiting_deadline).write(0);
        core::ptr::addr_of_mut!((*storage).flight).write(None);
        core::ptr::addr_of_mut!((*storage).gather_since).write(None);
        core::ptr::addr_of_mut!((*storage).budget).write(StepBudget {
            prefill_tokens: b.prefill_quantum,
            prefill_batch: b.max_batch,
            decode_batch: b.max_batch,
        });
        core::ptr::addr_of_mut!((*storage).activation).write(None);
        core::ptr::addr_of_mut!((*storage).engine_activation).write(false);
        core::ptr::addr_of_mut!((*storage).batch).write(workspace.batch);
        core::ptr::addr_of_mut!((*storage).output).write(workspace.output);
        core::ptr::addr_of_mut!((*storage).ready).write(workspace.ready);
        core::ptr::addr_of_mut!((*storage).events).write(workspace.events);
        core::ptr::addr_of_mut!((*storage).admission_cursor).write(0);
        core::ptr::addr_of_mut!((*storage).request_slots).write(request_slots);
        core::ptr::addr_of_mut!((*storage).accounting).write(accounting);
        core::ptr::addr_of_mut!((*storage).pending_state_tokens).write(0);
        core::ptr::addr_of_mut!((*storage).largest_pending_state_tokens).write(0);
        core::ptr::addr_of_mut!((*storage).step_ns).write(0);
        core::ptr::addr_of_mut!((*storage).state_refusal).write(0);
        core::ptr::addr_of_mut!((*storage).state_ceiling).write(0);
        core::ptr::addr_of_mut!((*storage).prefix).write(None);
        core::ptr::addr_of_mut!((*storage).prefix_charged).write(0);
        core::ptr::addr_of_mut!((*storage).prefix_ram_grant).write(None);
        core::ptr::addr_of_mut!((*storage).restored).write(PrefixStats::default());
        core::ptr::addr_of_mut!((*storage).prefix_sources).write([0; 3]);
    }
    /// The snapshot headroom this dynamic provider's RAM share leaves it,
    /// written by the owner each pass from the one ledger
    /// (`ObjectMemory::cache_room`), never from all free RAM. This is a
    /// ceiling, not a pin or allocation; every frame still reserves the same
    /// ObjectMemory bytes, and the Store gives back what a smaller share no
    /// longer covers (`Store::shed`). The ceiling never drops below what the
    /// Store holds now, nor below what the Instance's charges already take
    /// past its declared host bytes, so a shrinking share never fails a
    /// charge the Store has yet to give back, a Request admitted under a
    /// larger one, or the radix entry of a save already admitted. Image
    /// identity, declared Request slots and tensor geometry stay intact.
    pub(crate) fn set_prefix_ram(&mut self, bytes: u64) -> Result<()> {
        if self.state != InstanceState::Ready
            || self.prefix.is_some()
            || !self.engine.dynamic_prefix()
        {
            return Err(Error::State);
        }
        // What the Store holds now, not only its last refreshed charge: a
        // save admitted since that refresh already holds its frame.
        let bytes = bytes
            .max(self.prefix_charged)
            .max(self.engine.prefix_host_bytes())
            .max(self.accounting.host.saturating_sub(self.image.bounds.host));
        self.image
            .bounds
            .host
            .checked_add(bytes)
            .ok_or(Error::Capacity)?;
        self.prefix_ram_grant = Some(bytes);
        Ok(())
    }
    fn host_limit(&self) -> u64 {
        self.image
            .bounds
            .host
            .saturating_add(self.prefix_ram_grant.unwrap_or(0))
    }
    fn refresh_prefix_charge(&mut self) -> Result<()> {
        let bytes = self.engine.prefix_host_bytes();
        let host = self
            .accounting
            .host
            .checked_sub(self.prefix_charged)
            .and_then(|n| n.checked_add(bytes))
            .ok_or(Error::Capacity)?;
        if host > self.host_limit() {
            return Err(Error::Capacity);
        }
        self.accounting.host = host;
        self.prefix_charged = bytes;
        Ok(())
    }
    /// Image has drained and retired this idle Instance's original prefix
    /// frames. Refresh real charges before returning its optional RAM ceiling.
    pub(crate) fn release_prefix_ram(&mut self) -> Result<()> {
        if !matches!(
            self.state,
            InstanceState::Retained | InstanceState::Restoring | InstanceState::Retired
        ) || self.holds_requests()
            || self.engine.prefix_host_bytes() != 0
        {
            return Err(Error::State);
        }
        if let Err(error) = self.refresh_prefix_charge() {
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            {
                use crate::log::{put, put_hex};
                let mut line = [0u8; 96];
                let mut at = put(&mut line, 0, b"ROLE_ENGINE_POLL_PREFIX_CHARGE code=");
                at = put_hex(&mut line, at, error as u64);
                at = put(&mut line, at, b"\n");
                unsafe { crate::log::write_bytes(&line[..at]) };
            }
            return Err(error);
        }
        self.prefix_ram_grant = None;
        Ok(())
    }
    /// Engine-declared cache storage. A captured in-place immutable prefix may
    /// charge zero extra bytes when its storage is already in the Image pool.
    /// max_prompt excludes lengths for which the engine has no suffix frame.
    pub fn configure_prefix_layout(
        &mut self,
        enabled: bool,
        tokens: u32,
        max_prompt: u32,
        host_bytes: u64,
        device_bytes: u64,
    ) -> Result<()> {
        if self.state != InstanceState::Ready
            || self.accounting.live != 0
            || self.prefix.is_some()
            || self.request_slots == 0
            || tokens == 0
            || (enabled && max_prompt <= tokens)
            || max_prompt > self.image.bounds.max_prompt
        {
            return Err(Error::State);
        }
        let b = self.image.bounds;
        // In-place storage has one mutable suffix; sharing its prefix across
        // overlapping writers would violate cache ownership.
        if host_bytes == 0
            && device_bytes == 0
            && b.request_host <= b.host.saturating_sub(b.weights_host) / 2
            && b.request_device <= b.device.saturating_sub(b.weights_device) / 2
        {
            return Err(Error::Invalid);
        }
        let host = self
            .accounting
            .host
            .checked_add(host_bytes)
            .ok_or(Error::Capacity)?;
        let device = self
            .accounting
            .device
            .checked_add(device_bytes)
            .ok_or(Error::Capacity)?;
        if host > self.host_limit() || device > b.device {
            return Err(Error::Capacity);
        }
        self.accounting.host = host;
        self.accounting.device = device;
        self.prefix = Some(PrefixReservation {
            enabled,
            tokens,
            max_prompt,
            host: host_bytes,
            device: device_bytes,
        });
        Ok(())
    }
    /// Invalidate lookup only. Existing readers retain the immutable extent
    /// until release, so a concurrent cache miss cannot overwrite their KV.
    pub fn flush_prefix(&mut self) -> Result<()> {
        if self.state != InstanceState::Ready {
            return Err(Error::State);
        }
        if self.prefix.is_some() || self.engine.dynamic_prefix() {
            self.engine.invalidate_prefix()?;
            if let Some(flight) = self.flight.as_mut() {
                if flight.answered && flight.publish_ticket.is_none() {
                    // A terminal event may have left before its snapshot was
                    // started. A flush must not let that old Flight repopulate
                    // lookup afterward. Accepted copies keep their old drain.
                    flight.publish_cursor = flight.count;
                }
            }
        }
        Ok(())
    }
    /// Cache hits, publications and skipped input tokens accumulated so far.
    pub fn prefix_stats(&self) -> PrefixStats {
        self.restored
    }
    /// Skipped main input tokens by the restored checkpoint's physical tier.
    /// Candidates and pending/cancelled copies never enter these counters.
    pub fn prefix_sources(&self) -> [u64; 3] {
        self.prefix_sources
    }

    /// The Image this Instance was loaded from. It keeps the envelope the
    /// caller validated, including through retirement.
    pub fn image(&self) -> &Image {
        &self.image
    }
    /// The lifecycle state; admission is legal only in `Ready`.
    pub fn state(&self) -> InstanceState {
        self.state
    }
    /// Buffered, unadmitted token demand from the current serving pass.
    /// This grants no allocation, Request, readiness or placement completion.
    pub fn pending_state_tokens(&self) -> u64 {
        self.pending_state_tokens
    }
    /// Logical KV demand of still-owned Requests, rounded by the model's
    /// reservation granule. Reading this ledger does not borrow a backend's
    /// exclusive reservation source or claim that any bytes are unpinned.
    pub fn reserved_state_tokens(&self, granule: u32) -> Result<u64> {
        if !granule.is_power_of_two() {
            return Err(Error::Invalid);
        }
        self.requests.iter().flatten().try_fold(0u64, |sum, r| {
            let demand = u64::from(r.prompt) + u64::from(r.admission.output);
            sum.checked_add(demand.div_ceil(u64::from(granule)) * u64::from(granule))
                .ok_or(Error::Capacity)
        })
    }
    /// Replace the data observation for this pass; a completed waiter is not
    /// accumulated again on each failed reservation attempt.
    pub(crate) fn set_pending_state_tokens(&mut self, tokens: u64) {
        self.pending_state_tokens = tokens;
    }
    /// The largest single request among the buffered demand
    /// (`server::stage::largest_state_tokens`), for the KV growth rule.
    pub fn largest_pending_state_tokens(&self) -> u64 {
        self.largest_pending_state_tokens
    }
    /// The earliest next-token deadline among its Requests that still
    /// produce (`Request::deadline`: the first deadline until the first
    /// token, then one token interval past each acknowledged one), on the
    /// owner clock, for the owner's Step pacing (`owner_loop::paced_out`).
    pub fn earliest_deadline(&self) -> Option<u64> {
        self.requests
            .iter()
            .flatten()
            .filter(|r| {
                matches!(
                    r.state,
                    RequestState::Admitted | RequestState::Prefill | RequestState::Decode
                )
            })
            .map(|r| r.deadline)
            .min()
    }
    /// The earliest of those deadlines still ahead of `now`: None when every
    /// Request it produces for is already late (`owner_loop::paced_out`).
    pub fn earliest_on_time(&self, now: u64) -> Option<u64> {
        self.requests
            .iter()
            .flatten()
            .filter(|r| {
                matches!(
                    r.state,
                    RequestState::Admitted | RequestState::Prefill | RequestState::Decode
                )
            })
            .map(|r| r.deadline)
            .filter(|&deadline| deadline >= now)
            .min()
    }
    /// Its short-Step baseline (`step_baseline`); 0 until a Step emitted.
    pub fn step_ns(&self) -> u64 {
        self.step_ns
    }
    pub(crate) fn set_largest_pending_state_tokens(&mut self, tokens: u64) {
        self.largest_pending_state_tokens = tokens;
    }
    /// A growth of this Instance's KV for `tokens` of demand that nothing
    /// reclaimable could back (`Retained::grow_room`): the server ends the
    /// largest request waiting for it with an explicit error
    /// (`server::stage::end_refused`) instead of leaving it to wait. Returns
    /// false while owned Requests can release existing KV slots: a failed
    /// aggregate growth then keeps backpressure rather than refusing a waiter.
    pub fn refuse_state_demand(&mut self, tokens: u64) -> bool {
        // A growth includes still-owned reservations and the sum of waiting
        // wires. No backing for that aggregate does not mean any one waiter
        // cannot run: owned Requests can finish and release their KV slots.
        // Keep admission open and retry through the existing pool first.
        if self.holds_requests() {
            return false;
        }
        self.state_refusal = tokens.max(1);
        true
    }
    /// Whether a refused growth waits for the server to end a request.
    pub fn state_refused(&self) -> bool {
        self.state_refusal != 0
    }
    /// The demand a refused growth was for, once (`refuse_state_demand`).
    pub fn take_state_refusal(&mut self) -> Option<u64> {
        let tokens = core::mem::take(&mut self.state_refusal);
        (tokens != 0).then_some(tokens)
    }
    /// The most KV tokens its model lays out (`Resources::state_ceiling`),
    /// noted when its activation is retained ready.
    pub fn note_state_ceiling(&mut self, tokens: u64) {
        self.state_ceiling = tokens;
    }
    /// The most tokens one request's prompt and output may take: the
    /// Image's sequence bound and, once known, the model's largest KV
    /// layout. A request past it can never run, so `admit` refuses it for
    /// good (`Error::Invalid`) instead of leaving it to wait for room.
    pub fn state_ceiling(&self) -> u64 {
        let sequence = u64::from(self.image.bounds.max_sequence);
        if self.state_ceiling == 0 {
            sequence
        } else {
            sequence.min(self.state_ceiling)
        }
    }
    /// The admission policy this Instance runs under. The name is what the
    /// owner reports and what a configuration change names, so it lives with
    /// the policy rather than in a C string table.
    pub fn policy(&self) -> Policy {
        self.policy
    }
    /// The same retained model's Join bank. Borrowing it grants no right to
    /// publish during a Flight; its unsafe writer requires all readers drained.
    pub fn join_policy(&self) -> Option<crate::model::join::Bank<'_>> {
        self.engine.join_policy()
    }
    /// Read source availability for policy publication; this acquires no source.
    pub fn join_source(&self, layer: u32, key: u32) -> Result<crate::model::join::Eligibility> {
        self.engine.join_source(layer, key)
    }
    /// Last published read-only counter observation for an exact KV Object
    /// generation/placement version. It is input to policy hooks, never a pin,
    /// current-placement grant or a reason to attribute a later stale event.
    pub fn kv_usage(&self) -> Option<crate::memory::access::Usage> {
        self.kv_usage
    }
    /// This Instance's KV heat at `now` (`policy::kv`), which the VRAM
    /// pressure path reads: 0 is cold.
    pub fn kv_heat(&self, now: u64) -> u64 {
        self.kv_heat.at(now)
    }
    /// The mechanism accumulates observations beside accepted work. Publication
    /// remains at the existing between-Step observe hook below.
    pub(crate) fn stage_kv_usage(&mut self, usage: crate::memory::access::Usage) {
        self.kv_pending = Some(usage);
    }
    /// Latest published physical-state view observation. Counts cover a
    /// consecutive interval for that exact view/epoch, not all model state.
    pub fn state_usage(&self) -> Option<crate::memory::access::StateUsage> {
        self.state_usage
    }
    /// All independently accumulated physical-state views, borrowed from
    /// the retained model for a policy hook. The latest-row API above is a
    /// separate convenience snapshot; neither input grants ownership.
    pub fn state_counts(&self) -> Option<crate::memory::access::StateCounters<'_>> {
        self.engine.state_counts()
    }
    /// # Safety
    /// Original retained channel/PDB and active clear/drain epoch. The
    /// serialized owner excludes mapping/reassignment during this callback.
    pub(crate) unsafe fn stage_state_access(
        &mut self,
        event: crate::gpu::access::Event,
        binding: &crate::gpu::fault::Binding,
        configuration: crate::gpu::access::Configuration,
        epoch: u64,
    ) {
        let granule = configuration.mimc_granule_bytes();
        let address = event.address & !(granule - 1);
        let Ok(Some(view)) = self.engine.access_view(address, granule) else {
            return;
        };
        let mut usage = self.state_pending.or(self.state_usage);
        if crate::platform::objects::with_memory(|memory| {
            crate::memory::access::observe_state(
                memory, &mut usage, &view, event, binding, granule, epoch,
            )
        })
        .is_ok_and(|observation| observation.is_some())
        {
            self.state_pending = usage;
        }
    }
    /// Set the policy a control request names. Legal between Steps only: the
    /// ordering it changes is read as each Step selects its batch.
    pub fn set_policy(&mut self, policy: Policy) -> Result<()> {
        if self.flight.is_some() {
            return Err(Error::State);
        }
        self.policy = policy;
        self.placement = crate::engine::policy::PlacementState::new(policy.placement());
        self.engine.set_placement(self.placement.table());
        Ok(())
    }
    /// Attach a policy object the control port loaded
    /// (`policy::loaded::Policy`), between Steps. From the next Step on it
    /// writes this Instance's placement, adaptive-tier and draft tables; the
    /// table the Instance runs now stays until the object writes its first.
    ///
    /// A Flight holds the model's own tables across its Steps, so an
    /// attachment is refused while one is in flight and nothing changes.
    pub fn attach_policy(
        &mut self,
        object: alloc::boxed::Box<crate::engine::policy::loaded::Policy>,
    ) -> Result<()> {
        if self.flight.is_some() {
            return Err(Error::State);
        }
        self.attached = Some(object);
        // The first round runs now, on the numbers the mechanism measured so
        // far, so the table this Instance runs changes at the attachment and
        // not at some later Step.
        self.policy_round(self.engine.placement_counters().unwrap_or_default());
        Ok(())
    }
    /// The placement table this Instance's mechanism reads now.
    pub fn policy_table(&self) -> crate::engine::policy::Placement {
        self.placement.table()
    }
    /// One round of the attached object: the placement and adaptive-tier
    /// tables it writes, then the draft table. Nothing of it runs on a token
    /// path, and a refusal leaves every table as it was.
    fn policy_round(&mut self, counters: crate::engine::policy::Counters) {
        // The model's own kept inputs, read before the object borrows the
        // engine mutably for its draft table.
        let inputs = crate::engine::policy::loaded::Inputs::of(self);
        let link = crate::gpu::link_rate();
        // The model's Join bank, borrowed before the object and the engine
        // are borrowed mutably: publication goes through the same bank, and
        // its facts through the engine's own source view.
        let join = self
            .engine
            .join_policy()
            .map(|bank| crate::engine::policy::loaded::BankJoin::new(&self.engine, bank));
        let Some(object) = self.attached.as_mut() else {
            return;
        };
        let table = self.placement.table();
        let join = join
            .as_ref()
            .map(|join| join as &dyn crate::engine::policy::loaded::JoinTable);
        if let Some(next) = object.place(
            table,
            counters,
            link,
            self.engine.swap_table(),
            &inputs,
            join,
        ) {
            self.placement.set_table(next);
            self.engine.set_placement(next);
        }
        if let Some(drafts) = self.engine.draft_table() {
            object.draft(drafts, &inputs);
        }
    }
    /// Park a drained Instance while retaining its existing memory/channels.
    /// This first lifecycle keeps allocation reservations, not true eviction.
    pub fn retain(&mut self) -> Result<()> {
        if self.state != InstanceState::Drained || self.holds_requests() {
            return Err(Error::State);
        }
        self.state = InstanceState::Retained;
        Ok(())
    }
    /// A live Request (admitted and not yet acknowledged) or a Step in
    /// flight. Every park, wake and RAM release asks this one question
    /// (`retain`, `park_from`, `release_prefix_ram`, `placement_weights`,
    /// `detach_placement_channel`), so no park takes a live Request's state
    /// with it: the Request runs to its terminal event, then the Instance
    /// parks idle.
    pub fn holds_requests(&self) -> bool {
        self.accounting.live != 0 || self.flight.is_some()
    }
    /// Park only after Request/output work has drained. The engine's actual
    /// empty-batch Step owns placement; metadata alone cannot complete it.
    pub fn park(&mut self) -> Result<()> {
        self.park_from(InstanceState::Drained)
    }
    /// Pressure, and a control `park`, close admission only on an already
    /// idle Ready Instance. A refused engine placement leaves it Ready; an
    /// accepted one still needs the original empty-batch placement fence
    /// before becoming Retained.
    pub(crate) fn park_idle(&mut self) -> Result<bool> {
        match self.park_from(InstanceState::Ready) {
            Ok(()) => Ok(true),
            Err(Error::State) => Ok(false),
            Err(error) => Err(error),
        }
    }
    /// The one park: from `from`, holding no Request and no placement.
    fn park_from(&mut self, from: InstanceState) -> Result<()> {
        if self.state != from || self.holds_requests() || self.activation.is_some() {
            return Err(Error::State);
        }
        self.post_park()
    }
    /// When this Instance last had ready work (0: never), for the VRAM
    /// budget's park order.
    pub fn last_active_ns(&self) -> u64 {
        self.last_active_ns
    }
    /// A wake the owner measured: `wake_ns` from prepare through ready,
    /// reaching ready at `now`. It opens the window the VRAM budget counts
    /// this Instance's demand over.
    pub(crate) fn observe_wake(&mut self, wake_ns: u64, now: u64) {
        self.wake_ns = wake_ns;
        self.resident_since_ns = now;
        self.admitted_at_wake = self.accounting.admitted;
    }
    /// What the VRAM budget's value of this Instance is made of at `now`
    /// (`policy::budget::value`): the Requests admitted since its last wake
    /// and the time since, that wake's measured time, and the device bytes
    /// charged to it.
    pub fn budget_measured(&self, now: u64) -> crate::engine::policy::budget::Measured {
        crate::engine::policy::budget::Measured {
            requests: self
                .accounting
                .admitted
                .saturating_sub(self.admitted_at_wake),
            resident_ns: if self.resident_since_ns == 0 {
                0
            } else {
                now.saturating_sub(self.resident_since_ns)
            },
            wake_ns: self.wake_ns,
            vram_bytes: self.accounting.device,
        }
    }
    /// Its latest resident placement request's place in the order such
    /// requests were posted across Instances, for the wake order.
    pub fn placement_order(&self) -> u64 {
        self.placement_order
    }
    /// The earliest deadline among the requests waiting for this Instance
    /// since its latest wake was posted, for the wake order.
    pub fn waiting_deadline(&self) -> Option<u64> {
        (self.waiting_deadline != 0).then_some(self.waiting_deadline)
    }
    /// A request waiting for this Instance hands it its deadline on the
    /// owner clock (`server::stage::request_deadline`); 0 is a request
    /// without one. The earliest stands until the next wake is posted.
    pub fn note_waiting_deadline(&mut self, deadline: u64) {
        if deadline != 0 && (self.waiting_deadline == 0 || deadline < self.waiting_deadline) {
            self.waiting_deadline = deadline;
        }
    }
    fn post_park(&mut self) -> Result<()> {
        let ticket = self.engine.post_placement(false)?;
        if ticket == 0 {
            self.fail_at(
                b"ROLE_INSTANCE_FAILED step=post_park image_layout=",
                Error::Quarantined,
            );
            return Err(Error::Quarantined);
        }
        self.activation = Some(ticket);
        self.engine_activation = true;
        self.state = InstanceState::Parking;
        Ok(())
    }
    /// Record what the owner measured of this Instance's last Step, so
    /// `activate` can route by it.
    pub fn observe(&mut self, seen: &crate::engine::policy::Observation) {
        if let Some(usage) = self.kv_pending.take() {
            self.kv_usage = Some(usage);
            // The same publication folds it into the KV hot/cold table.
            self.kv_heat
                .observe(usage, crate::platform::envelope::now_ns());
        }
        if let Some(usage) = self.state_pending.take() {
            self.state_usage = Some(usage);
        }
        self.step_ns = step_baseline(self.step_ns, seen.elapsed_ns);
        self.costs.observe(seen, crate::engine::policy::SELECT_GPU);
        let counters = self.engine.placement_counters().unwrap_or_default();
        // An attached object runs the whole between-Steps round for this
        // Instance: placement, the adaptive tier and the draft table. The
        // compiled-in rounds below are the fallback for an Instance no
        // object was attached to, so exactly one of the two writes a table.
        if self.attached.is_some() {
            self.policy_round(counters);
            return;
        }
        // The draft policy, between Steps: it learns from the window that
        // ran and writes the next window's drafts.
        if let Some(table) = self.engine.draft_table() {
            crate::engine::policy::draft_round(&mut self.draft, table);
        }
        // The placement policy, between Steps: it reads what the model's
        // mechanism counted and writes the tables the mechanism reads. A
        // model that measures nothing has no round to run.
        if self.engine.placement_counters().is_none() {
            return;
        }
        let link = crate::gpu::link_rate();
        let changed = self
            .placement
            .observe(counters, link, self.engine.swap_table());
        if let Some(table) = changed {
            self.engine.set_placement(table);
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            {
                use crate::log::{put, put_hex};
                let mut line = [0u8; 96];
                let mut at = put(&mut line, 0, b"ROLE_POLICY_PLACEMENT pcie_auto=");
                at = put_hex(&mut line, at, table.pcie_auto.map_or(u64::MAX, u64::from));
                at = put(&mut line, at, b" jobs=");
                at = put_hex(&mut line, at, counters.pool_jobs);
                at = put(&mut line, at, b"\n");
                unsafe { crate::log::write_bytes(&line[..at]) };
            }
        }
    }
    /// A newly bound model counts from zero, so the placement and draft
    /// policies start over, placement from the Instance's policy's table.
    pub(crate) fn restart_placement(&mut self) -> crate::engine::policy::Placement {
        self.placement = crate::engine::policy::PlacementState::new(self.policy.placement());
        self.draft =
            crate::engine::policy::draft::DraftPolicy::new(crate::engine::policy::draft::MAX_T);
        self.placement.table()
    }
    /// The tier this Instance routes to, or `None` while nothing is measured.
    pub fn route(&self) -> Option<usize> {
        // An attached object routes too, so every policy goes through a
        // table: the measured costs in, the variant out. A model with no
        // object routes by the compiled-in rule.
        if let Some(object) = self.attached.as_deref() {
            return object.route(&self.costs);
        }
        crate::engine::policy::route_cheapest(Some(&self.costs))
    }
    /// Post the engine's empty-batch placement Step that brings a `Retained` or
    /// `Activating` Instance back into service, invalidating prefix lookups first.
    /// `poll_placement` publishes the arrival; a zero ticket means `Failed`.
    pub fn activate(&mut self) -> Result<()> {
        // A just-registered Instance activates from `Activating`; one that was
        // parked activates from `Retained`. Both post the engine's own
        // empty-batch placement Step, which is the fence readiness waits on.
        // An unloaded Instance keeps its entry and its Image: the entry's
        // state is `0` ("unloaded") rather than gone, so `load` reaches here
        // with `Retired` and the same resident placement rebuilds the model
        // over the retained owner's body, upload and program list. That is
        // the C's unload/load pair, where `load` re-posted the Image from
        // disk to the same service.
        if self.state == InstanceState::Retired {
            self.reload()?;
            self.state = InstanceState::Activating;
        }
        // `reload` refills the engine from the Image and publishes `Ready`,
        // which is a claim this Instance has not earned after an unload: the
        // C's `load` re-posted the Image and waited for the placement. The
        // resident placement below rebuilds the body, resources and
        // acceptance over the same retained owner and fences the activation,
        // so the state it starts from is `Activating`.
        if !matches!(
            self.state,
            InstanceState::Retained | InstanceState::Activating
        ) || self.activation.is_some()
        {
            return Err(Error::State);
        }
        if self.prefix.is_some() {
            self.engine.invalidate_prefix()?;
        }
        // Cost routing: a measured CPU tier cheaper than the GPU keeps the
        // weights where the copy already put them, and `activate` restores the
        // resident program instead. Nothing measured yet means the GPU, which
        // is what the resident program is for.
        let resident = !matches!(self.route(), Some(crate::engine::policy::SELECT_CPU));
        let ticket = self.engine.post_placement(resident)?;
        if ticket == 0 {
            self.fail_at(
                b"ROLE_INSTANCE_FAILED step=activate image_layout=",
                Error::Quarantined,
            );
            return Err(Error::Quarantined);
        }
        self.activation = Some(ticket);
        self.engine_activation = true;
        self.placement_order = PLACEMENTS.fetch_add(1, core::sync::atomic::Ordering::Relaxed) + 1;
        self.waiting_deadline = 0;
        self.state = InstanceState::Restoring;
        Ok(())
    }
    /// Publish readiness after an activation Step has fenced.
    ///
    /// Registration writes `Activating`, not `Ready`. The C set ready after
    /// the weights, initial state and channel were proven; for a typed
    /// Instance those arrive through this call, which is made only when the
    /// caller holds that proof - the device's own completion, not the fact
    /// that an Image was parsed.
    pub fn complete_activation(&mut self, step: &(impl ActivationStep + ?Sized)) -> Result<()> {
        if self.state != InstanceState::Activating || self.activation.is_some() {
            return Err(Error::State);
        }
        if !step.activation_batch_empty() || step.activation_id() == 0 {
            return Err(Error::Invalid);
        }
        match step.activation_state() {
            ActivationState::Pending => Err(Error::State),
            ActivationState::Complete => {
                self.state = InstanceState::Ready;
                Ok(())
            }
            ActivationState::Cancelled => Err(Error::State),
            ActivationState::Failed(error) => {
                self.fail_at(
                    b"ROLE_INSTANCE_FAILED step=complete_activation image_layout=",
                    Error::Quarantined,
                );
                Err(error)
            }
            ActivationState::Quarantined => {
                self.fail_at(
                    b"ROLE_INSTANCE_FAILED step=complete_activation image_layout=",
                    Error::Quarantined,
                );
                Err(Error::Quarantined)
            }
        }
    }
    /// Stop scheduling a quiet activation without withdrawing its original
    /// placement or making its unfinished Step a readiness proof.
    pub(crate) fn suspend_activation(&mut self, ticket: Option<u64>) -> Result<()> {
        let expected = if ticket.is_some() {
            InstanceState::Restoring
        } else {
            InstanceState::Activating
        };
        if self.state != expected
            || self.activation != ticket
            || self.engine_activation != ticket.is_some()
            || self.holds_requests()
        {
            return Err(Error::State);
        }
        if ticket.is_some() {
            self.state = InstanceState::Retained;
        }
        Ok(())
    }
    pub(crate) fn resume_activation(&mut self, ticket: Option<u64>) -> Result<()> {
        if self.state
            != (if ticket.is_some() {
                InstanceState::Retained
            } else {
                InstanceState::Activating
            })
            || self.activation != ticket
            || self.engine_activation != ticket.is_some()
            || self.holds_requests()
        {
            return Err(Error::State);
        }
        self.state = if ticket.is_some() {
            InstanceState::Restoring
        } else {
            InstanceState::Activating
        };
        Ok(())
    }
    /// A wake the RAM budget refused before the activation pipeline took it
    /// (`Retained::refuse_wake`): the resident placement `activate` posted,
    /// `ticket`, is withdrawn and the Instance is `Retained` again, its Image
    /// and every retained owner untouched, so a later request wakes it. The
    /// engine forgets its own placement record in the same call
    /// (`refuse_wake`).
    #[cfg_attr(not(feature = "kernel"), allow(dead_code))]
    pub(crate) fn withdraw_restore(&mut self, ticket: u64) -> Result<()> {
        if self.state != InstanceState::Restoring
            || !self.engine_activation
            || self.activation != Some(ticket)
            || self.holds_requests()
        {
            return Err(Error::State);
        }
        self.activation = None;
        self.engine_activation = false;
        self.state = InstanceState::Retained;
        Ok(())
    }
    /// A first activation the RAM budget could not admit
    /// (`Owner::defer_activation`): the registered Instance is `Retained`
    /// with nothing placed, as a fully evicted one is, and its first request
    /// wakes it through the same pipeline.
    #[cfg_attr(not(feature = "kernel"), allow(dead_code))]
    pub(crate) fn defer_activation(&mut self) -> Result<()> {
        if self.state != InstanceState::Activating
            || self.activation.is_some()
            || self.holds_requests()
        {
            return Err(Error::State);
        }
        self.state = InstanceState::Retained;
        self.placement_weights(0, 0)
    }
    /// The current owner-issued placement operation, without completion proof.
    pub(crate) fn placement_ticket(&self) -> Option<u64> {
        self.engine_activation.then_some(self.activation).flatten()
    }
    /// Poll the placement Step `activate` or `park` posted: `Ok(false)` while it is
    /// outstanding, `Ok(true)` once it fenced, publishing `Ready` for a restore and
    /// `Retained` for a park. An engine error records `Failed`.
    pub fn poll_placement(&mut self) -> Result<bool> {
        if !self.engine_activation
            || !matches!(
                self.state,
                InstanceState::Parking | InstanceState::Restoring | InstanceState::Activating
            )
        {
            return Err(Error::State);
        }
        match self
            .engine
            .poll_placement(self.activation.ok_or(Error::State)?)
        {
            Ok(false) => Ok(false),
            Ok(true) => {
                self.activation = None;
                self.engine_activation = false;
                self.state = if self.state == InstanceState::Parking {
                    InstanceState::Retained
                } else {
                    InstanceState::Ready
                };
                Ok(true)
            }
            Err(error) => {
                self.fail_at(
                    b"ROLE_INSTANCE_FAILED step=poll_placement image_layout=",
                    error,
                );
                Err(Error::Quarantined)
            }
        }
    }
    /// Bind an empty-batch disk/DMA Step before rematerializing this Image.
    /// No Request may enter until the entire activation graph has fenced.
    pub fn begin_restore(&mut self, step: &impl ActivationStep) -> Result<()> {
        if self.state != InstanceState::Retained || self.activation.is_some() {
            return Err(Error::State);
        }
        if !step.activation_batch_empty() || step.activation_id() == 0 {
            return Err(Error::Invalid);
        }
        if self.prefix.is_some() {
            self.engine.invalidate_prefix()?;
        }
        self.activation = Some(step.activation_id());
        self.state = InstanceState::Restoring;
        Ok(())
    }
    /// Poll the caller's activation Step for a `Restoring` Instance. `Stale` when
    /// the Step is not the bound one; a cancelled or failed Step returns to
    /// `Retained` with its error, a quarantined one records `Failed`.
    pub fn poll_restore(&mut self, step: &impl ActivationStep) -> Result<bool> {
        if self.engine_activation
            || self.state != InstanceState::Restoring
            || self.activation != Some(step.activation_id())
        {
            return Err(Error::Stale);
        }
        match step.activation_state() {
            ActivationState::Pending => Ok(false),
            ActivationState::Complete => {
                self.activation = None;
                self.state = InstanceState::Ready;
                Ok(true)
            }
            ActivationState::Cancelled => {
                self.activation = None;
                self.state = InstanceState::Retained;
                Err(Error::State)
            }
            ActivationState::Failed(error) => {
                self.activation = None;
                self.state = InstanceState::Retained;
                Err(error)
            }
            ActivationState::Quarantined => {
                self.fail_at(
                    b"ROLE_INSTANCE_FAILED step=poll_restore image_layout=",
                    Error::Quarantined,
                );
                Err(Error::Quarantined)
            }
        }
    }
    /// The `plan` hook's answer for one admission, or the compiled-in plan
    /// when no object is attached: the queue and the request in, the Step's
    /// sizing out.
    pub fn plan(
        &self,
        queue: &crate::engine::policy::Queue,
        request: &crate::engine::policy::Request,
        budget: u64,
    ) -> crate::engine::policy::Plan {
        if let Some(object) = self.attached.as_deref() {
            if let Some(plan) = object.plan(queue, request, budget) {
                return plan;
            }
        }
        crate::engine::policy::plan(queue, request, budget, budget)
    }
    /// The queue as `policy::fill` reads it: what is waiting, the rows it
    /// would take, and this Image's own row capacity. A request's rows are
    /// its prompt plus its output, so the figure is a bound rather than a
    /// measurement - the policy only needs it to decide how many to take.
    pub fn queue(&self) -> crate::engine::policy::Queue {
        let (waiting, _) = self.request_counts();
        let rows: u64 = self
            .requests
            .iter()
            .flatten()
            .filter(|r| !matches!(r.state, RequestState::Quarantined | RequestState::Cancelled))
            .map(|r| u64::from(r.admission.output).saturating_add(u64::from(r.position)))
            .sum();
        // The capacity is the Image's batch bound; the `batch` policy
        // turns it into the Step's rows.
        let capacity = self.image.bounds.max_batch as u64;
        crate::engine::policy::Queue {
            waiting: u32::try_from(waiting).unwrap_or(u32::MAX),
            rows,
            capacity,
        }
    }
    /// Owner snapshot: queued versus device/output work, without clocks.
    pub fn request_counts(&self) -> (u64, u64) {
        let mut running = 0;
        for r in self.requests.iter().flatten() {
            let posted = self
                .flight
                .is_some_and(|f| self.batch[..f.count].iter().any(|w| w.handle == r.handle));
            if posted
                || r.restoring.is_some()
                || matches!(
                    r.state,
                    RequestState::Restoring
                        | RequestState::Completing
                        | RequestState::Done
                        | RequestState::Draining
                        | RequestState::Cancelled
                        | RequestState::Quarantined
                )
            {
                running += 1;
            }
        }
        (self.accounting.live - running, running)
    }
    /// Reload the validated Image after full retirement. Keep handle generations
    /// and lifetime counters; old Request handles must never become current.
    pub fn reload(&mut self) -> Result<()> {
        if self.state != InstanceState::Retired {
            return Err(Error::State);
        }
        // `candidate` starts an unnamed Image (`name` zeroed, `publishes_prefix`
        // true). The model's own `validate_image` compares both against the
        // Image's header, so a reload must carry the name the first load
        // recorded, or `load` refuses with `Invalid` (job
        // `bench-activation-modelos-qwen-1795081075535812289`: `code=5` is
        // `expected.name() != image.name()`).
        let name = self.image.name();
        let name = &name[..name.iter().position(|b| *b == 0).unwrap_or(name.len())];
        let mut image = Image::candidate(self.image.identity, self.image.bounds);
        if !name.is_empty() {
            image = image.named(name)?;
        }
        image.publishes_prefix = self.image.publishes_prefix();
        image.validate(self.image.identity)?;
        if self.engine.load(&image).is_err() {
            self.fail_at(
                b"ROLE_INSTANCE_FAILED step=reload image_layout=",
                Error::Quarantined,
            );
            return Err(Error::Quarantined);
        }
        image.state = ImageState::Available;
        self.image = image;
        self.accounting.host = self.image.bounds.weights_host;
        self.accounting.device = self.image.bounds.weights_device;
        self.state = InstanceState::Ready;
        Ok(())
    }
    /// Update weight charges only after the Image's placement has completed.
    pub(crate) fn placement_weights(&mut self, host: u64, device: u64) -> Result<()> {
        let charged = host
            .checked_add(self.prefix_charged)
            .ok_or(Error::Capacity)?;
        if !matches!(self.state, InstanceState::Retained | InstanceState::Ready)
            || self.holds_requests()
            || charged > self.host_limit()
            || device > self.image.bounds.device
        {
            return Err(Error::State);
        }
        self.accounting.host = charged;
        self.accounting.device = device;
        Ok(())
    }
    /// The Request slots the workspace reserved, including any slot the prefix
    /// cache borrows.
    pub fn request_capacity(&self) -> usize {
        self.request_slots
    }
    /// The most events one `poll_step` can return: the batch width, doubled for a
    /// mixed-step engine, capped by the slot count.
    pub fn event_capacity(&self) -> usize {
        self.request_slots.min(
            self.image
                .bounds
                .max_batch
                .saturating_mul(if self.engine.mixed_steps() { 2 } else { 1 }),
        )
    }
    /// A copy of the lifetime counters, including the bytes charged now.
    pub fn accounting(&self) -> Accounting {
        self.accounting
    }
    /// Maximum atomic HTTP batch for this Image, including prefix charges.
    pub fn admission_capacity(&self) -> usize {
        let b = self.image.bounds;
        let (host, device) = self
            .prefix
            .as_ref()
            .map(|c| (c.host, c.device))
            .unwrap_or((0, 0));
        self.request_slots
            .min(b.max_batch)
            .min(
                b.host
                    .saturating_sub(b.weights_host)
                    .saturating_sub(host)
                    .checked_div(b.request_host)
                    .unwrap_or(self.request_slots as u64) as usize,
            )
            .min(
                b.device
                    .saturating_sub(b.weights_device)
                    .saturating_sub(device)
                    .checked_div(b.request_device)
                    .unwrap_or(self.request_slots as u64) as usize,
            )
    }
    /// Reserve an entire admission transaction before any engine side effects.
    pub fn available_admissions(&self) -> usize {
        if self.state != InstanceState::Ready {
            return 0;
        }
        let b = self.image.bounds;
        let free = (0..self.request_slots)
            .filter(|&i| self.requests[i].is_none() && self.generations[i] < u32::MAX)
            .count();
        free.min(self.admission_capacity())
            .min(
                self.host_limit()
                    .saturating_sub(self.accounting.host)
                    .checked_div(b.request_host)
                    .unwrap_or(self.request_slots as u64) as usize,
            )
            .min(
                b.device
                    .saturating_sub(self.accounting.device)
                    .checked_div(b.request_device)
                    .unwrap_or(self.request_slots as u64) as usize,
            )
    }
    /// Reserve a Request and return its Handle. The prompt must be nonempty, no
    /// longer than `max_prompt`, every token below the vocabulary, and prompt plus
    /// output within `max_sequence`; `output` must be in `1..=max_output`, and the
    /// session/request pair must name no live Request. An uncertain prefix restore
    /// quarantines the slot and fails the Instance.
    pub fn admit(&mut self, a: Admission, prompt: &[u32]) -> Result<Handle> {
        self.refresh_prefix_charge()?;
        if self.state != InstanceState::Ready {
            return Err(Error::State);
        }
        let b = self.image.bounds;
        let n = u32::try_from(prompt.len()).map_err(|_| Error::Invalid)?;
        if a.session == 0
            || a.request == 0
            || n == 0
            || n > b.max_prompt
            || a.output == 0
            || a.output > b.max_output
            || n.checked_add(a.output)
                .filter(|n| *n <= b.max_sequence)
                .is_none()
            || prompt.iter().any(|t| *t >= b.vocab)
            || u64::from(n) + u64::from(a.output) > self.state_ceiling()
        {
            return Err(Error::Invalid);
        }
        if self
            .requests
            .iter()
            .flatten()
            .any(|r| r.admission.session == a.session && r.admission.request == a.request)
        {
            return Err(Error::Invalid);
        }
        let host = self
            .accounting
            .host
            .checked_add(b.request_host)
            .ok_or(Error::Capacity)?;
        let device = self
            .accounting
            .device
            .checked_add(b.request_device)
            .ok_or(Error::Capacity)?;
        if host > self.host_limit() || device > b.device {
            return Err(Error::Capacity);
        }
        let limit = self.request_slots;
        let slot = (0..limit)
            .map(|offset| (self.admission_cursor + offset) % limit)
            .find(|i| self.requests[*i].is_none() && self.generations[*i] < u32::MAX)
            .ok_or(Error::Capacity)?;
        let cacheable = a.sharing_scope != 0
            && match self.prefix.as_ref() {
                Some(c) => n > c.tokens && n <= c.max_prompt,
                None => self.engine.dynamic_prefix(),
            };
        self.generations[slot] += 1; // never wrap a stale capability back into validity
        let handle = Handle {
            slot: slot as u32,
            generation: self.generations[slot],
        };
        let mut r = Request {
            cacheable,
            restoring: None,
            retire_after_publish: None,
            admission: a,
            handle,
            state: RequestState::Admitted,
            prompt: n,
            position: 0,
            token: 0,
            sequence: 0,
            deadline: a.first_deadline,
        };
        self.engine.reserve(r.work(), prompt, a.output)?;
        // A model that resumed a kept conversation reads only the rest, so
        // the Request's Steps start where the model's state stands.
        let resumed = self.engine.resumed(r.work());
        if resumed > 0 && resumed < n {
            r.position = resumed;
            r.state = RequestState::Prefill;
        }
        self.requests[slot] = Some(r);
        self.admission_cursor = (slot + 1) % limit;
        self.accounting.live += 1;
        self.accounting.admitted += 1;
        self.accounting.peak = self.accounting.peak.max(self.accounting.live);
        self.accounting.host = host;
        self.accounting.device = device;
        if resumed == 0 && a.sharing_scope != 0 && self.prefix.as_ref().map_or(true, |c| c.enabled)
        {
            let result = self
                .engine
                .start_prefix_restore(r.work(), prompt, a.sharing_scope);
            match result {
                Ok(result) => self.accept_prefix_restore(slot, result)?,
                Err(_) => return Err(self.quarantine_restore(slot)),
            }
        }
        Ok(handle)
    }
    fn quarantine_restore(&mut self, slot: usize) -> Error {
        self.requests[slot].as_mut().unwrap().state = RequestState::Quarantined;
        self.fail_at(
            b"ROLE_INSTANCE_FAILED step=quarantine_restore image_layout=",
            Error::Quarantined,
        );
        Error::Quarantined
    }
    fn accept_prefix_restore(&mut self, slot: usize, result: PrefixRestore) -> Result<()> {
        if let PrefixRestore::Pending(ticket) = result {
            if self
                .requests
                .iter()
                .enumerate()
                .any(|(other, r)| other != slot && r.is_some_and(|r| r.restoring == Some(ticket)))
            {
                return Err(self.quarantine_restore(slot));
            }
        }
        let r = self.requests[slot].as_mut().unwrap();
        match result {
            PrefixRestore::Pending(ticket) => {
                if ticket == 0 || r.restoring.is_some_and(|old| old != ticket) {
                    return Err(self.quarantine_restore(slot));
                }
                r.restoring = Some(ticket);
                if r.state != RequestState::Cancelling {
                    r.state = RequestState::Restoring;
                }
            }
            PrefixRestore::Miss => {
                r.restoring = None;
                if r.state != RequestState::Cancelling {
                    r.state = RequestState::Admitted;
                }
            }
            PrefixRestore::Restored(receipt) => {
                if receipt.consumed == 0 || receipt.consumed >= r.prompt {
                    return Err(self.quarantine_restore(slot));
                }
                // A cancelled transfer may finish successfully; the data fence
                // retires, but cancellation must never publish a serving hit.
                r.restoring = None;
                if r.state != RequestState::Cancelling {
                    r.position = receipt.consumed;
                    r.state = RequestState::Prefill;
                    self.restored.hits = self.restored.hits.saturating_add(1);
                    self.restored.skipped_tokens = self
                        .restored
                        .skipped_tokens
                        .saturating_add(receipt.consumed as u64);
                    let tier = match receipt.source {
                        crate::memory::Tier::Vram => 0,
                        crate::memory::Tier::Ram => 1,
                        crate::memory::Tier::Disk => 2,
                    };
                    self.prefix_sources[tier] =
                        self.prefix_sources[tier].saturating_add(receipt.consumed as u64);
                }
            }
        }
        Ok(())
    }
    fn poll_prefix_restores(&mut self) -> Result<()> {
        for slot in 0..self.request_slots {
            if let Some(ticket) = self.requests[slot].and_then(|r| r.restoring) {
                match self.engine.poll_prefix_restore(ticket) {
                    Ok(result) => self.accept_prefix_restore(slot, result)?,
                    Err(_) => return Err(self.quarantine_restore(slot)),
                }
            }
        }
        Ok(())
    }
    fn request(&self, session: u64, h: Handle) -> Result<&Request> {
        let r = self
            .requests
            .get(h.slot as usize)
            .and_then(Option::as_ref)
            .ok_or(Error::Stale)?;
        if r.handle != h || r.admission.session != session {
            return Err(Error::Stale);
        }
        Ok(r)
    }
    /// The Request's state; `Stale` when the Handle is no longer current in that
    /// session.
    pub fn request_state(&self, session: u64, h: Handle) -> Result<RequestState> {
        Ok(self.request(session, h)?.state)
    }
    /// Ask for cancellation. `Done` and `Cancelled` are settled and return `Ok`;
    /// anything else publishes `Cancelling` and keeps the reservation until the
    /// device fences and the transport acknowledges.
    pub fn cancel(&mut self, session: u64, h: Handle) -> Result<()> {
        let state = self.request(session, h)?.state;
        if state == RequestState::Quarantined {
            return Err(Error::Quarantined);
        }
        if matches!(state, RequestState::Done | RequestState::Cancelled) {
            return Ok(());
        }
        let slot = h.slot as usize;
        if state != RequestState::Cancelling {
            self.requests[slot].as_mut().unwrap().state = RequestState::Cancelling;
            if let Some(ticket) = self.requests[slot].unwrap().restoring {
                if self.engine.cancel_prefix_restore(ticket).is_err() {
                    return Err(self.quarantine_restore(slot));
                }
            }
        }
        Ok(())
    }
    /// Cancel every unsettled Request of `session` (one connection's), as
    /// `cancel` does each; returns how many were asked to stop.
    pub fn cancel_session(&mut self, session: u64) -> Result<usize> {
        let mut cancelled = 0;
        while let Some(h) = self
            .requests
            .iter()
            .flatten()
            .find(|r| {
                r.admission.session == session
                    && !matches!(
                        r.state,
                        RequestState::Done
                            | RequestState::Cancelling
                            | RequestState::Cancelled
                            | RequestState::Quarantined
                    )
            })
            .map(|r| r.handle)
        {
            self.cancel(session, h)?;
            cancelled += 1;
        }
        Ok(cancelled)
    }
    /// Roll back a serialized admission transaction before any advance/output.
    pub fn withdraw_admission(&mut self, session: u64, h: Handle) -> Result<()> {
        if self
            .flight
            .is_some_and(|f| self.batch[..f.count].iter().any(|w| w.handle == h))
        {
            return Err(Error::State);
        }
        let r = self.request(session, h)?;
        if r.sequence != 0 || !matches!(r.state, RequestState::Admitted | RequestState::Prefill) {
            return Err(Error::State);
        }
        // reserve/prefix restoration is fenced; no transport output exists.
        self.requests[h.slot as usize].as_mut().unwrap().state = RequestState::Cancelled;
        self.acknowledge(session, h, 0)
    }
    /// First acknowledge each output; after the last, separately retire the
    /// transport reference. No descriptor/arena reuse while a frame is pending.
    pub fn acknowledge(&mut self, session: u64, h: Handle, now: u64) -> Result<()> {
        let r = *self.request(session, h)?;
        if r.state == RequestState::Completing {
            let r = self.requests[h.slot as usize].as_mut().unwrap();
            r.state = if r.sequence == r.admission.output {
                RequestState::Done
            } else {
                RequestState::Decode
            };
            r.deadline = now.saturating_add(r.admission.token_interval);
            return Ok(());
        }
        if !matches!(r.state, RequestState::Done | RequestState::Cancelled) {
            return Err(Error::State);
        }
        if r.retire_after_publish.is_some() {
            return Err(Error::Stale);
        }
        if self.flight.is_some_and(|flight| {
            self.batch[..flight.count]
                .iter()
                .any(|work| work.handle == h)
        }) {
            // A terminal output may leave at its compute fence. Its transport
            // reference is acknowledged exactly once; the retained Flight
            // keeps the original buffers, slot and accounting through copying.
            self.requests[h.slot as usize]
                .as_mut()
                .unwrap()
                .retire_after_publish = Some(now);
            return Ok(());
        }
        if self.engine.release(r.work()).is_err() {
            self.requests[h.slot as usize].as_mut().unwrap().state = RequestState::Quarantined;
            self.fail_at(
                b"ROLE_INSTANCE_FAILED step=acknowledge image_layout=",
                Error::Quarantined,
            );
            return Err(Error::Quarantined);
        }
        // The terminal transport reference has been acknowledged and the
        // engine released its actual reservation. Not an inferred completion
        // from admission, a timeout, or a merely posted model Step.
        crate::log::note(
            b"ROLE_REQUEST_RETIRED session=",
            &[
                (b"", session),
                (b" request=", u64::from(r.admission.request)),
                (b" handle=", u64::from(h.slot)),
                (b" generation=", u64::from(h.generation)),
                (b" prompt=", u64::from(r.prompt)),
                (b" output=", u64::from(r.admission.output)),
                (b" sequence=", u64::from(r.sequence)),
                (
                    b" cancelled=",
                    u64::from(r.state == RequestState::Cancelled),
                ),
                (b" now_ns=", now),
                (b" image_layout=", self.image.identity().layout),
            ],
        );
        self.requests[h.slot as usize] = None;
        self.accounting.live -= 1;
        self.accounting.released += 1;
        self.accounting.host -= self.image.bounds.request_host;
        self.accounting.device -= self.image.bounds.request_device;
        if self.state == InstanceState::Quiescing && self.accounting.live == 0 {
            self.state = InstanceState::Drained;
        }
        Ok(())
    }
    /// Whether a submitted Step is still outstanding.
    pub fn step_in_flight(&self) -> bool {
        self.flight.is_some()
    }
    /// A prompt batching deadline belongs to this Instance. Idle or decode
    /// work clears only its own deadline; other Instances cannot restart it.
    pub fn gather_ready(&mut self, ready: ReadyWork, window: u64, now: u64) -> bool {
        if ready.prefill == 0 || ready.decode != 0 || window == 0 {
            self.gather_since = None;
            return true;
        }
        let since = *self.gather_since.get_or_insert(now);
        now.saturating_sub(since) >= window
    }
    /// Count the Requests waiting to prefill and to decode; restoring, cancelling
    /// and finished Requests are not counted.
    pub fn ready_work(&self) -> ReadyWork {
        let mut ready = ReadyWork::default();
        for r in self.requests.iter().flatten() {
            if matches!(
                r.state,
                RequestState::Admitted | RequestState::Prefill | RequestState::Decode
            ) {
                if self
                    .engine
                    .committed_output(Work {
                        count: 1,
                        ..r.work()
                    })
                    .is_ok_and(|token| token.is_none())
                {
                    if r.position < r.prompt {
                        ready.prefill += 1;
                    } else {
                        ready.decode += 1;
                    }
                }
            }
        }
        ready
    }
    /// Limits may be updated while a Step runs; only its successor sees them.
    /// Clamp requested upper bounds to the Image's declared capacities.
    pub fn configure_step_budget(&mut self, mut budget: StepBudget) -> Result<()> {
        if !matches!(self.state, InstanceState::Ready | InstanceState::Quiescing)
            || budget.prefill_tokens == 0
            || budget.prefill_batch == 0
            || budget.decode_batch == 0
        {
            return Err(Error::Invalid);
        }
        budget.prefill_tokens = budget.prefill_tokens.min(
            self.image
                .bounds
                .max_prompt
                .max(self.image.bounds.prefill_quantum),
        );
        budget.prefill_batch = budget.prefill_batch.min(self.image.bounds.max_batch);
        budget.decode_batch = budget.decode_batch.min(self.image.bounds.max_batch);
        self.budget = budget;
        Ok(())
    }
    fn quarantine_batch(&mut self, count: usize) -> Error {
        for w in &self.batch[..count] {
            self.requests[w.handle.slot as usize]
                .as_mut()
                .unwrap()
                .state = RequestState::Quarantined;
        }
        self.fail_at(
            b"ROLE_INSTANCE_FAILED step=quarantine_batch image_layout=",
            Error::Quarantined,
        );
        Error::Quarantined
    }
    /// Publish one step. Admission may continue while its fence is outstanding.
    pub fn submit_step(&mut self) -> Result<bool> {
        if self.flight.is_some() {
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            {
                use crate::log::{put, put_hex};
                let mut line = [0u8; 96];
                let mut at = put(&mut line, 0, b"ROLE_ENGINE_SUBMIT_FLIGHT state=");
                at = put_hex(&mut line, at, self.state as u64);
                at = put(&mut line, at, b"\n");
                unsafe { crate::log::write_bytes(&line[..at]) };
            }
            return Err(Error::State);
        }
        if !matches!(self.state, InstanceState::Ready | InstanceState::Quiescing) {
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            {
                use crate::log::{put, put_hex};
                let mut line = [0u8; 128];
                let mut at = put(&mut line, 0, b"ROLE_ENGINE_SUBMIT_STATE state=");
                at = put_hex(&mut line, at, self.state as u64);
                at = put(&mut line, at, b" live=");
                at = put_hex(&mut line, at, self.accounting.live);
                at = put(&mut line, at, b" act=");
                at = put_hex(&mut line, at, u64::from(self.activation.is_some()));
                at = put(&mut line, at, b"\n");
                unsafe { crate::log::write_bytes(&line[..at]) };
            }
            return Err(Error::State);
        }
        if self.engine.prefix_restore_serializes_steps()
            && self
                .requests
                .iter()
                .flatten()
                .any(|r| r.restoring.is_some())
        {
            return Ok(false);
        }
        let eligible = |r: &Request| {
            matches!(
                r.state,
                RequestState::Admitted | RequestState::Prefill | RequestState::Decode
            ) && self
                .engine
                .committed_output(Work {
                    count: 1,
                    ..r.work()
                })
                .is_ok_and(|token| token.is_none())
        };
        let mut first: Option<usize> = None;
        for offset in 0..self.request_slots {
            let i = (self.cursor + offset) % self.request_slots;
            if let Some(r) = self.requests[i].filter(eligible) {
                if first.is_none()
                    || (self.policy == Policy::Deadline
                        && r.deadline < self.requests[first.unwrap()].unwrap().deadline)
                {
                    first = Some(i);
                }
            }
        }
        // A mixed engine runs every ready prompt with every ready decode row
        // in one Prefill Step, so decode never waits a separate prefill Step.
        let mixed = self.engine.mixed_steps();
        if mixed {
            for offset in 0..self.request_slots {
                let i = (self.cursor + offset) % self.request_slots;
                if self.requests[i]
                    .filter(eligible)
                    .is_some_and(|r| r.position < r.prompt)
                {
                    first = Some(i);
                    break;
                }
            }
        }
        // A token deadline alone can starve new prefill until the old Request
        // ends. At a fenced boundary alternate ready phases for batched engines;
        // deadline/round-robin still orders Requests within the chosen phase.
        if !mixed && self.image.bounds.max_batch > 1 {
            if let Some(previous) = self.last_phase {
                let mut alternate: Option<usize> = None;
                for offset in 0..self.request_slots {
                    let i = (self.cursor + offset) % self.request_slots;
                    if let Some(r) = self.requests[i].filter(eligible) {
                        let phase = if r.position < r.prompt {
                            Phase::Prefill
                        } else {
                            Phase::Decode
                        };
                        if phase != previous
                            && (alternate.is_none()
                                || (self.policy == Policy::Deadline
                                    && r.deadline
                                        < self.requests[alternate.unwrap()].unwrap().deadline))
                        {
                            alternate = Some(i);
                        }
                    }
                }
                if alternate.is_some() {
                    first = alternate;
                }
            }
        }
        let Some(first) = first else {
            return Ok(false);
        };
        let phase = if self.requests[first].unwrap().position < self.requests[first].unwrap().prompt
        {
            Phase::Prefill
        } else {
            Phase::Decode
        };
        self.output.fill(u32::MAX);
        let limit = if phase == Phase::Prefill {
            self.budget.prefill_batch
        } else {
            self.budget.decode_batch
        };
        let mut n = 0;
        let mut decode_rows = 0;
        let combined = self.image.bounds.max_batch;
        let mixing = mixed && phase == Phase::Prefill;
        // Native causal metadata has a decode prefix followed by prompt rows.
        // Preserve rotation inside each class, and leave one prompt slot when
        // choosing a Prefill Step. Both classes share the Image's batch bound.
        for class in 0..if mixing { 2 } else { 1 } {
            for offset in 0..self.request_slots {
                let i = (first + offset) % self.request_slots;
                if let Some(r) = self.requests[i].filter(eligible) {
                    let p = if r.position < r.prompt {
                        Phase::Prefill
                    } else {
                        Phase::Decode
                    };
                    let take = if mixing && class == 0 {
                        p == Phase::Decode
                            && decode_rows < self.budget.decode_batch
                            && n < combined.saturating_sub(1)
                    } else {
                        p == phase && n - decode_rows < limit && n < combined
                    };
                    if take {
                        decode_rows += usize::from(mixing && class == 0);
                        self.batch[n] = r.work();
                        n += 1;
                        self.requests[i].as_mut().unwrap().state = if p == Phase::Prefill {
                            RequestState::Prefill
                        } else {
                            RequestState::Decode
                        };
                    }
                }
            }
        }
        if phase == Phase::Prefill {
            if let Some(cache) = self.prefix.as_mut() {
                if cache.host == 0
                    && cache.device == 0
                    && self.batch[..n]
                        .iter()
                        .any(|w| w.position < w.count && w.position < cache.tokens)
                {
                    // Even uncacheable prompts overwrite an in-place pool.
                    self.engine.invalidate_prefix()?;
                }
            }
        }
        let live = self.requests.iter().flatten().count() as u32;
        for index in 0..n {
            let work = self.batch[index];
            let request = self.requests[work.handle.slot as usize]
                .as_ref()
                .ok_or(Error::Stale)?;
            let prefill = work.position < work.count;
            self.ready[index] = crate::engine::policy::batch::ReadyRequest {
                key: crate::engine::policy::batch::RequestKey {
                    session: request.admission.session,
                    request: request.admission.request,
                    slot: request.handle.slot,
                    generation: request.handle.generation,
                },
                phase: if prefill {
                    Phase::Prefill
                } else {
                    Phase::Decode
                },
                position: request.position,
                remaining_prompt: request.prompt.saturating_sub(request.position),
                remaining_output: request.admission.output.saturating_sub(request.sequence),
                ready_tokens: u32::from(!prefill),
                max_proposals: 0,
                committed_version: crate::memory::Version::default(),
            };
        }
        let quantum = if phase == Phase::Prefill {
            // Dynamic snapshots need a consumed prefix shorter than the
            // prompt, so a later hit can run its last input and output head.
            // Let the model prefer its original numerical block boundary.
            // Pass the cap into the provider so its retained quantum and
            // this Flight advance by the same amount. Private/no-cache work
            // and a fixed-prefix policy keep their original budget.
            let mut requested = self.budget.prefill_tokens;
            if self.prefix.is_none() && self.engine.dynamic_prefix() {
                for w in &self.batch[..n] {
                    let r = self.requests[w.handle.slot as usize].as_ref().unwrap();
                    let remaining = r.prompt.saturating_sub(r.position);
                    if r.cacheable && remaining > 1 {
                        if let Some(tokens) = self
                            .engine
                            .preferred_prefix_tokens(r.position, remaining - 1)?
                        {
                            if tokens == 0 || tokens >= remaining {
                                return Err(Error::Invalid);
                            }
                            requested = requested.min(tokens);
                        }
                    }
                }
            }
            let chosen = self.engine.prefill_quantum(
                requested,
                self.image.bounds.prefill_quantum,
                &self.batch[..n],
            )?;
            if chosen == 0 || chosen > requested {
                return Err(Error::Invalid);
            }
            for index in 0..n {
                if self.ready[index].phase == Phase::Prefill {
                    self.ready[index].ready_tokens = chosen.min(self.ready[index].remaining_prompt);
                }
            }
            chosen
        } else {
            0
        };
        self.gather_since = None;
        self.flight = Some(Flight {
            phase,
            first,
            count: n,
            complete: false,
            prefill_quantum: quantum,
            publish_cursor: 0,
            publish_ticket: None,
            answered: false,
        });
        match self.engine.submit_batch(
            self.instance,
            live,
            phase,
            &self.batch[..n],
            &mut self.output[..n],
            &mut self.ready[..n],
        ) {
            Ok(complete) => self.flight.as_mut().unwrap().complete = complete,
            Err(error) => {
                #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                unsafe {
                    crate::platform::envelope::write_str(
                        c"ROLE_ENGINE_SUBMIT_ERROR code=".as_ptr().cast(),
                    );
                    crate::platform::envelope::role_hex(error as u64);
                    crate::platform::envelope::write_str(c"; batch_quarantined\n".as_ptr().cast());
                }
                let _ = error;
                return Err(self.quarantine_batch(n));
            }
        }
        Ok(true)
    }
    // Snapshot publication is part of this Flight's lifetime. No next Step
    // may mutate its producing bank; terminal transport retirement also waits
    // for the selected publications. Providers own storage/key matching.
    /// Whether this row still owes its original snapshot publication.
    fn prefix_publication_due(&self, flight: &Flight, w: Work) -> bool {
        let r = self.requests[w.handle.slot as usize].unwrap();
        // Once the Step has answered, the Request's position is already
        // past this Step's rows.
        let prefill = flight.phase == Phase::Prefill && w.position < w.count;
        let position = if flight.answered {
            r.position
        } else if prefill {
            r.position
                .saturating_add(flight.prefill_quantum)
                .min(r.prompt)
        } else {
            r.position + 1
        };
        // A final generated answer still owns its committed input state.
        // Publish that consumed sequence before transport can release it,
        // using the same Flight/ticket/fence as prompt checkpoints.
        let finished =
            position >= r.prompt && r.sequence + u32::from(!flight.answered) == r.admission.output;
        let eligible = !matches!(r.state, RequestState::Cancelling | RequestState::Cancelled)
            && r.cacheable
            && match self.prefix.as_ref() {
                Some(c) => prefill && c.enabled && w.position < c.tokens && position >= c.tokens,
                None => self.engine.dynamic_prefix() && (prefill || finished),
            };
        eligible
    }
    fn poll_prefix_publications(&mut self) -> Result<bool> {
        let mut flight = self.flight.ok_or(Error::State)?;
        while flight.publish_cursor < flight.count {
            let w = self.batch[flight.publish_cursor];
            let r = self.requests[w.handle.slot as usize].unwrap();
            if flight.publish_ticket.is_none() && !self.prefix_publication_due(&flight, w) {
                flight.publish_cursor += 1;
                continue;
            }
            self.refresh_prefix_charge()?;
            self.engine.set_prefix_budget(
                self.host_limit()
                    .saturating_sub(self.accounting.host.saturating_sub(self.prefix_charged)),
            );
            if r.state == RequestState::Cancelling {
                if let Some(ticket) = flight.publish_ticket {
                    self.engine.cancel_prefix_publish(ticket)?;
                }
            }
            let result = match flight.publish_ticket {
                Some(ticket) => self.engine.poll_prefix_publish(ticket),
                None => self
                    .engine
                    .start_prefix_publish(w, r.admission.sharing_scope),
            };
            match result {
                Ok(PrefixPublish::Pending(ticket))
                    if ticket != 0 && flight.publish_ticket.is_none_or(|old| old == ticket) =>
                {
                    flight.publish_ticket = Some(ticket);
                    self.flight = Some(flight);
                    return Ok(false);
                }
                Ok(PrefixPublish::Published) => {
                    self.restored.publishes = self.restored.publishes.saturating_add(1);
                }
                Ok(PrefixPublish::Skipped) => {}
                _ => return Err(self.quarantine_batch(flight.count)),
            }
            flight.publish_cursor += 1;
            flight.publish_ticket = None;
        }
        self.flight = Some(flight);
        Ok(true)
    }
    /// Poll once, returning None while compute or snapshot copies own this Step.
    pub fn poll_step(&mut self, events: &mut [Option<Event>]) -> Result<Option<usize>> {
        if events.len()
            < self
                .flight
                .map_or(usize::from(self.request_slots != 0), |f| f.count)
        {
            return Err(Error::Capacity);
        }
        events.fill(None);
        self.refresh_prefix_charge()?;
        if !matches!(self.state, InstanceState::Ready | InstanceState::Quiescing) {
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            {
                use crate::log::{put, put_hex};
                let mut line = [0u8; 128];
                let mut at = put(&mut line, 0, b"ROLE_ENGINE_POLL_STATE state=");
                at = put_hex(&mut line, at, self.state as u64);
                at = put(&mut line, at, b" flight=");
                at = put_hex(&mut line, at, u64::from(self.flight.is_some()));
                at = put(&mut line, at, b" live=");
                at = put_hex(&mut line, at, self.accounting.live);
                at = put(&mut line, at, b"\n");
                unsafe { crate::log::write_bytes(&line[..at]) };
            }
            return Err(Error::State);
        }
        if let Err(error) = self.poll_prefix_restores() {
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            {
                use crate::log::{put, put_hex};
                let mut line = [0u8; 96];
                let mut at = put(&mut line, 0, b"ROLE_ENGINE_POLL_RESTORES code=");
                at = put_hex(&mut line, at, error as u64);
                at = put(&mut line, at, b"\n");
                unsafe { crate::log::write_bytes(&line[..at]) };
            }
            return Err(error);
        }
        let Some(mut flight) = self.flight else {
            for r in self.requests.iter_mut().flatten() {
                if r.state == RequestState::Cancelling && r.restoring.is_none() {
                    r.state = RequestState::Draining; // no outstanding device fence
                    r.state = RequestState::Cancelled;
                    events[0] = Some(Event {
                        handle: r.handle,
                        request: r.admission.request,
                        session: r.admission.session,
                        token: 0,
                        sequence: r.sequence,
                        terminal: true,
                        cancelled: true,
                    });
                    return Ok(Some(1));
                }
            }
            // These answers were produced and committed by an earlier
            // Step. Deliver them through the same transport acknowledgement
            // state, without opening an empty Step or touching device queues.
            for offset in 0..self.request_slots {
                let slot = (self.cursor + offset) % self.request_slots;
                let Some(r) = self.requests[slot].filter(|r| {
                    r.restoring.is_none() && matches!(r.state,
                        RequestState::Admitted | RequestState::Prefill | RequestState::Decode)
                })
                else {
                    continue;
                };
                let Some(token) = self.engine.committed_output(Work {
                    count: 1,
                    ..r.work()
                })?
                else {
                    continue;
                };
                if token >= self.image.bounds.vocab {
                    return Err(self.quarantine_batch(0));
                }
                let r = self.requests[slot].as_mut().unwrap();
                r.position += 1;
                if r.position < r.prompt {
                    r.state = RequestState::Prefill;
                    continue;
                }
                r.sequence += 1;
                r.token = token;
                r.state = RequestState::Completing;
                events[0] = Some(Event {
                    handle: r.handle,
                    request: r.admission.request,
                    session: r.admission.session,
                    token,
                    sequence: r.sequence,
                    terminal: r.sequence == r.admission.output,
                    cancelled: false,
                });
                self.cursor = (slot + 1) % self.request_slots;
                return Ok(Some(1));
            }
            return Ok(Some(0));
        };
        let n = flight.count;
        if !flight.complete {
            match self.engine.poll_batch(&mut self.output[..n]) {
                Ok(false) => {
                    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                    unsafe {
                        crate::log::ring::poll_serial()
                    };
                    return Ok(None);
                }
                Ok(true) => {}
                Err(_error) => {
                    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                    {
                        use crate::log::{put, put_hex};
                        let mut line = [0u8; 160];
                        let mut at = put(&mut line, 0, b"ROLE_ENGINE_POLL_BATCH code=");
                        at = put_hex(&mut line, at, _error as u64);
                        at = put(&mut line, at, b" outlen=");
                        at = put_hex(&mut line, at, self.output.len() as u64);
                        at = put(&mut line, at, b" n=");
                        at = put_hex(&mut line, at, n as u64);
                        at = put(&mut line, at, b"\n");
                        unsafe { crate::log::write_bytes(&line[..at]) };
                    }
                    return Err(self.quarantine_batch(n));
                }
            }
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            if self.batch[..n].iter().any(|work| work.position == 0) {
                crate::log::note(b"ROLE_ENGINE_DELIVERY compute_done request=", &[
                    (b"", u64::from(self.batch[0].request)), (b" rows=", n as u64),
                ]);
            }
            flight.complete = true;
            self.flight = Some(flight);
        }
        if self.output[..n]
            .iter()
            .any(|t| *t >= self.image.bounds.vocab)
        {
            return Err(self.quarantine_batch(n));
        }
        // The Step answers at its compute fence. The prompt checkpoints it
        // publishes (design.md: "prompt checkpoints ... use `Commit`") copy
        // state that only this Instance's next Step writes, so the flight,
        // not the answer, waits for them: 27B's first tokens at B16 waited
        // for 16 serial checkpoints (`bench-qwen38-27b-nvfp4-modelos-fixed-r1`,
        // 2,790 to 2,851 ms). A Step with a row being cancelled answers
        // after them. Terminal answers can leave
        // at this fence too: acknowledge records their transport release while
        // the Flight retains every buffer read by the snapshot copy.
        let answered_now = !flight.answered && self.answers_before_publishing(&flight);
        let mut emitted = 0;
        if answered_now {
            emitted = self.answer(&flight, events, false);
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            if self.batch[..n].iter().any(|work| work.position == 0) {
                crate::log::note(b"ROLE_ENGINE_DELIVERY events_ready request=", &[
                    (b"", u64::from(self.batch[0].request)), (b" emitted=", emitted as u64),
                ]);
            }
            flight.answered = true;
            self.flight = Some(flight);
            if events[..emitted]
                .iter()
                .flatten()
                .any(|event| event.terminal)
                && self.batch[..n]
                    .iter()
                    .any(|work| self.prefix_publication_due(&flight, *work))
            {
                // Let the owner drain the already-fenced terminal event before
                // starting a snapshot's CPU mapping/preparation. The next poll
                // starts that same copy; this Flight still owns every source.
                return Ok(Some(emitted));
            }
        }
        match self.poll_prefix_publications() {
            Ok(true) => {}
            Ok(false) => {
                if !answered_now || emitted == 0 {
                    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                    unsafe {
                        crate::log::ring::poll_serial()
                    };
                }
                return Ok((answered_now && emitted != 0).then_some(emitted));
            }
            Err(error) => {
                #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                {
                    use crate::log::{put, put_hex};
                    let mut line = [0u8; 96];
                    let mut at = put(&mut line, 0, b"ROLE_ENGINE_POLL_PUBLISH code=");
                    at = put_hex(&mut line, at, error as u64);
                    at = put(&mut line, at, b"\n");
                    unsafe { crate::log::write_bytes(&line[..at]) };
                }
                return Err(error);
            }
        }
        // All request buffers remain owned until compute AND snapshot fences.
        self.flight = None;
        // A Step that answered early still owes its rows cancelled since.
        emitted += self.answer(&flight, &mut events[emitted..], flight.answered);
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        if self.batch[..n].iter().any(|work| work.position == 0) {
            crate::log::note(b"ROLE_ENGINE_DELIVERY events_ready request=", &[
                (b"", u64::from(self.batch[0].request)), (b" emitted=", emitted as u64),
            ]);
        }
        // Both source/copy fences drained. A transport already acknowledged
        // its terminal output owes no further callback to release this state.
        for row in 0..n {
            let slot = self.batch[row].handle.slot as usize;
            let release = self.requests[slot].as_mut().and_then(|request| {
                request
                    .retire_after_publish
                    .take()
                    .map(|at| (request.admission.session, request.handle, at))
            });
            if let Some((session, handle, acknowledged)) = release {
                let now = crate::platform::envelope::now_ns().max(acknowledged);
                self.acknowledge(session, handle, now)?;
            }
        }
        self.last_phase = Some(flight.phase);
        self.cursor = (flight.first + 1) % self.request_slots;
        self.accounting.steps += n as u64;
        Ok(Some(emitted))
    }
    /// Answers may leave at the compute fence unless cancellation needs a
    /// drained snapshot. Transport release retains the same Flight's state.
    fn answers_before_publishing(&self, flight: &Flight) -> bool {
        self.batch[..flight.count].iter().all(|work| {
            self.requests[work.handle.slot as usize]
                .is_some_and(|request| request.state != RequestState::Cancelling)
        })
    }
    /// Advance each row of `flight` past its Step and write its events;
    /// `cancelled_only` answers just the rows being cancelled.
    fn answer(
        &mut self,
        flight: &Flight,
        events: &mut [Option<Event>],
        cancelled_only: bool,
    ) -> usize {
        let (n, phase) = (flight.count, flight.phase);
        let mut emitted = 0;
        for (j, w) in self.batch[..n].iter().enumerate() {
            let r = self.requests[w.handle.slot as usize].as_mut().unwrap();
            if r.state == RequestState::Cancelling {
                r.state = RequestState::Cancelled;
                events[emitted] = Some(Event {
                    handle: r.handle,
                    request: r.admission.request,
                    session: r.admission.session,
                    token: 0,
                    sequence: r.sequence,
                    terminal: true,
                    cancelled: true,
                });
                emitted += 1;
                continue;
            }
            if cancelled_only {
                continue;
            }
            // A decode row riding in a mixed Prefill Step advances one token.
            let prefill = phase == Phase::Prefill && w.position < w.count;
            r.position = if prefill {
                r.position
                    .saturating_add(flight.prefill_quantum)
                    .min(r.prompt)
            } else {
                r.position + 1
            };
            if r.position < r.prompt {
                r.state = RequestState::Prefill;
                continue;
            }
            r.sequence += 1;
            r.token = self.output[j];
            r.state = RequestState::Completing;
            events[emitted] = Some(Event {
                handle: r.handle,
                request: r.admission.request,
                session: r.admission.session,
                token: r.token,
                sequence: r.sequence,
                terminal: r.sequence == r.admission.output,
                cancelled: false,
            });
            emitted += 1;
        }
        emitted
    }
    /// The budget has selected this live neighbour for a waiting Image.
    /// Closing admission does not interrupt an accepted Step; its original
    /// Requests continue in Quiescing until their terminal acknowledgements.
    pub(crate) fn yield_for_room(&mut self) -> Result<bool> {
        if self.state != InstanceState::Ready || self.accounting.live == 0 {
            return Ok(false);
        }
        self.quiesce()?;
        Ok(true)
    }
    /// Close admission and drain: `Drained` at once when nothing is live, else
    /// `Quiescing` until the last `acknowledge`. Must precede `retire`, `retain` and
    /// `park`; a registered but never activated Instance drains here.
    pub fn quiesce(&mut self) -> Result<()> {
        // An Instance that never activated holds no Request: admission is
        // closed until the fence, so it drains at once rather than leaking.
        if self.state == InstanceState::Activating && self.accounting.live == 0 {
            self.state = InstanceState::Drained;
            return Ok(());
        }
        if self.state != InstanceState::Ready {
            return Err(Error::State);
        }
        self.state = if self.accounting.live == 0 {
            InstanceState::Drained
        } else {
            InstanceState::Quiescing
        };
        Ok(())
    }
    /// Release the prefix reservation and unload the engine, publishing `Retired`
    /// for the Instance and its Image. Legal only from `Drained` or `Retained`, so
    /// every Request must be acknowledged and every Step fenced first. A State
    /// refusal keeps the same drained Instance for a later retirement attempt.
    pub fn retire(&mut self) -> Result<()> {
        if !matches!(self.state, InstanceState::Drained | InstanceState::Retained) {
            return Err(Error::State);
        }
        match self.engine.unload() {
            Ok(()) => {}
            // The idle runtime may still own its worker while the stop is
            // acknowledged. Keep this Instance and its reservations retryable.
            Err(Error::State) => return Err(Error::State),
            Err(_) => {
                self.fail_at(
                    b"ROLE_INSTANCE_FAILED step=retire image_layout=",
                    Error::Quarantined,
                );
                return Err(Error::Quarantined);
            }
        }
        if let Some(cache) = self.prefix.take() {
            self.accounting.host -= cache.host;
            self.accounting.device -= cache.device;
        }
        self.state = InstanceState::Retired;
        self.image.state = ImageState::Retired;
        self.accounting.host = 0;
        self.prefix_charged = 0;
        self.accounting.device = 0;
        Ok(())
    }
}

/// Resident placement requests posted so far, across all Instances: the
/// clock-free order the VRAM budget wakes parked Instances in.
static PLACEMENTS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// The owner loop's view of a served Instance.
///
/// The loop asks for one Step's worth of work; every method here is the
/// Instance's own, under the names the loop uses. `gather` passes a zero
/// window, because a Step whose whole prefill fits starts at once.
impl<E: Engine> crate::engine::owner_loop::Instance for Instance<E> {
    fn in_flight(&self) -> bool {
        self.step_in_flight()
    }
    fn needs_poll(&self) -> bool {
        // Failed compute retains its Flight and therefore channel occupancy.
        // Only its existing recovery owner may retire those uncertain fences;
        // poll_step accepts Ready/Quiescing and cannot service that failure.
        // Repeated State errors here would stop every later Instance's turn.
        matches!(self.state, InstanceState::Ready | InstanceState::Quiescing)
            && (self.flight.is_some()
                || self.requests.iter().flatten().any(|r| {
                    r.restoring.is_some()
                        || r.state == RequestState::Cancelling
                        || (matches!(r.state,
                            RequestState::Admitted | RequestState::Prefill | RequestState::Decode)
                            && self
                                .engine
                                .committed_output(Work {
                                    count: 1,
                                    ..r.work()
                                })
                                .map_or(true, |token| token.is_some()))
                }))
    }
    fn ready(&self) -> Result<crate::engine::owner_loop::Ready> {
        let ready = self.ready_work();
        Ok(crate::engine::owner_loop::Ready {
            prefill: ready.prefill,
            decode: ready.decode,
        })
    }
    fn gather(&mut self, ready: crate::engine::owner_loop::Ready, now: u64) -> bool {
        if !ready.idle() {
            self.last_active_ns = now;
        }
        self.gather_ready(
            ReadyWork {
                prefill: ready.prefill,
                decode: ready.decode,
            },
            0,
            now,
        )
    }
    fn budget(&mut self, tokens: u32, prefill: u32, decode: u32) -> Result<()> {
        // The Step's prompt batch is `policy::fill`'s, read where the batch
        // is sized (`gather`): a second clamp here would arrive after the
        // flight and change nothing.
        self.configure_step_budget(StepBudget {
            prefill_tokens: tokens,
            prefill_batch: prefill as usize,
            decode_batch: decode as usize,
        })
    }
    fn submit(&mut self) -> Result<bool> {
        self.submit_step()
    }
    fn poll(&mut self, events: &mut [Option<Event>]) -> Result<Option<usize>> {
        self.poll_step(events)
    }
    fn ack(&mut self, event: &Event, now: u64) -> Result<()> {
        self.acknowledge(event.session, event.handle, now)
    }
    fn observe(&mut self, seen: &crate::engine::policy::Observation) {
        crate::engine::objects::Instance::observe(self, seen)
    }
    fn route(&self) -> Option<usize> {
        crate::engine::objects::Instance::route(self)
    }
    fn device_busy_ns(&self) -> u64 {
        self.engine.device_busy_ns()
    }
    fn step_ns(&self) -> u64 {
        crate::engine::objects::Instance::step_ns(self)
    }
    fn earliest_deadline(&self) -> Option<u64> {
        crate::engine::objects::Instance::earliest_deadline(self)
    }
    fn earliest_on_time(&self, now: u64) -> Option<u64> {
        crate::engine::objects::Instance::earliest_on_time(self, now)
    }
}

/// The Step time the owner paces an Instance by (`owner_loop::paced_out`):
/// a shorter Step takes it at once, a longer one moves it an eighth of the
/// way. A long prefill Step then does not hold the decode Steps after it
/// back (RQ1 count-6 on e8609c447 paced by the last Step alone: 0.6B TPOT
/// medians 8.9-19.5 ms, but first tokens at medians of 1.7-2.5 s, 25 s for
/// one, against 0.15 s in the fixed twin), and contention that lengthens a
/// few Steps moves it little.
pub(crate) fn step_baseline(held: u64, seen: u64) -> u64 {
    if held == 0 || seen <= held {
        seen
    } else {
        held + (seen - held) / 8
    }
}

#[cfg(test)]
#[path = "objects_tests/tests.rs"]
pub(crate) mod tests;
