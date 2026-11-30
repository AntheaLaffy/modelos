// SPDX-License-Identifier: MIT
//! Flash's implementation of the OS runtime port, in caller-retained storage.
//!
//! The round is the model's own: `Forward` names the stages and the Expert
//! walks, and `prepare` publishes exactly the Ops it emits, in its order.
//! Nothing here allocates a Step or a transport, and no round is invented
//! from a caller's configuration.
use super::forward::{self, Expert, FlashRound, Forward};
use super::program::{packet_run, rank_scan, Program as Compiled, Registry};
use super::prompt_step::{self, Stage};
use super::Model;
use crate::qwen3::execution::Readback;
use modelos_core::{
    engine::prompt::{MAX_LAYERS, MAX_STAGES},
    gpu::{
        channel::Channel,
        execution::{GpuDevice, Key},
        page_tables::Mapping,
        program::Storage,
    },
    memory::Version,
    model::{self as os_model, program::RetiredStep, ProgramInfo, Runtime},
    step::ROUND_NODES,
    step::{Node, Op},
    Error, Image, Phase, Result, Work,
};

mod checkpoint_runtime;
mod checkpoints;
mod composition;
mod native_execution;
mod native_frame;
mod native_inputs;
mod native_mtp;
mod native_window;
mod prompt;
mod resident;
pub(crate) use checkpoints::{CheckpointBoundaries, CheckpointResume};
pub use composition::{
    Composition, CompositionFrame, CompositionLayout, DeviceBuffer, DraftBatch, DraftRound,
    GroupBuffers, HostBuffer, PromptInputs,
};
pub use native_execution::{NativeExecutionArguments, NativeExecutionFrame, NativeExecutionLayout};
pub(crate) use native_frame::{NativeHost, NativeLayerFrame, NativeLayerLayout, NativeLayerPlaces};
pub(crate) use native_inputs::{
    NativeInputFrame, NativeInputLayout, NativeInputPlaces, NativePleInputs,
};
pub use native_mtp::NativeMtpLayout;
pub(crate) use native_mtp::{NativeMtpFrame, NativeMtpInput, NativeMtpPlaces};
pub use native_window::NativeWindowLayout;
pub(crate) use native_window::{NativeCommitInputs, NativeWindowFrame, NativeWindowPlaces};
pub use resident::ResidentSources;

/// What a Flash request needs across a round: its prompt and output budget.
///
/// The prompt is copied at admission, so the scheduler's reusable buffer is
/// not retained, and the budget is what `sample` bounds. Both live here
/// because Flash commits per token, with no KV page to reserve.
struct Request<'a> {
    work: Work,
    prompt: RequestTokens<'a>,
    count: usize,
    budget: u32,
    /// The rows this Request's state holds: positions below `frontier` are
    /// committed, and `prompt` holds every token up to it, the prompt's and
    /// then the ones the rounds computed. The runtime may run ahead of the
    /// engine (a window keeps several tokens; a slot window runs every live
    /// Request's next row); an engine round whose tokens are known runs
    /// nothing and answers from `prompt`.
    frontier: u32,
    /// The state slot (`Live::slots`) that holds it, once it ran a row.
    bank: Option<usize>,
    /// The draft head's proposals for the window at `drafts_at`.
    drafts: [u32; MAX_WINDOW],
    draft_count: usize,
    drafts_at: u32,
    /// A prefill forward is replayed in publication runs, because one
    /// submission takes fewer than 2^21 push words and the 505-row template's
    /// 6,804 publications are 2,746,487. This is the first publication the
    /// next round replays; the round that replays the last ones is the one
    /// that advances `frontier`.
    packet_cursor: u32,
    checkpoints: CheckpointBoundaries,
}

/// Native sequences borrow their own part of the charged argument Object.
/// Captured and device-less runtimes retain the existing inline storage.
enum RequestTokens<'a> {
    Inline([u32; MAX_PROMPT]),
    Charged(&'a mut [u32]),
}
impl core::ops::Deref for RequestTokens<'_> {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        match self {
            Self::Inline(tokens) => tokens,
            Self::Charged(tokens) => tokens,
        }
    }
}
impl core::ops::DerefMut for RequestTokens<'_> {
    fn deref_mut(&mut self) -> &mut [u32] {
        match self {
            Self::Inline(tokens) => tokens,
            Self::Charged(tokens) => tokens,
        }
    }
}

/// The most rows a window runs (the Live port's own token count is 8).
const MAX_WINDOW: usize = 8;

/// The most rows one prefill round runs. A prefill's rows are not a Live
/// port's: they arrive as the copies the runtime stages itself (one 4-byte
/// copy per row, `prefill_row_copies`), so this is storage, and it is the
/// Image's own widest prefill template that has to fit. The prefill
/// templates shipped so far run 505 or 512 rows, and one round of either is
/// one template, so the round arrays hold the widest. A window's rows are
/// still `MAX_WINDOW`: the two widths are different questions, and only the
/// window's is the token port's.
pub(crate) const MAX_PREFILL: usize = 512;

/// The widest prefill round the runtime runs: the template's own rows. Every
/// publication is part of the forward (each runs 24 of the template's QMDs),
/// so a round's packet words do not follow its rows; a round is cut into
/// `Submission`-sized publication runs instead (`packet_run`). This bound is
/// the round storage's, and the template is what sets the real width.
pub(crate) const PREFILL_ROWS: u32 = MAX_PREFILL as u32;

/// The words a run of packets spends before its first packet and after its
/// last: the context setup (7), the root and its acquire (16 + 6), and the
/// Program's own release (8).
const PACKET_FRAME: usize = 7 + 22 + 8;

/// The push words one prefill publication run may spend: a `Submission`
/// accepts fewer than 2^21, and the run also carries the recorder's tail —
/// the local pushbuffer, one gather copy a bank (23 words each, as
/// `StagingLayout::for_launches` states), one root and the device timer —
/// and the frame above, which a run of packets spends outside its packets.
const PACKET_BUDGET: usize =
    (1 << 21) - 1 - ((MAX_COPIES + 2) * 23 + 13 + 4096 + PACKET_FRAME + PACKET_SLACK);

/// What a run leaves free in the arena after its last packet: one page, so a
/// run's non-packet writes (its copies, its root, its timers and its release)
/// never reach the arena's own end. Measured: a run of 5,154 packets left 267
/// words before this, and a 379-word packet crossed it by 112.
const PACKET_SLACK: usize = 4096;

/// The same budget for the layout, which must size the push arena with the
/// run the runtime will ask for.
pub(crate) const fn packet_budget() -> usize {
    PACKET_BUDGET
}

/// What a packet run writes outside its packets, which the arena adds to the
/// packets' own words.
pub(crate) const fn packet_frame() -> usize {
    PACKET_FRAME
}

/// What a round runs and, once the owner has its picks, what it accepted.
#[derive(Clone, Copy)]
struct Round {
    /// The Request's slot in `requests`.
    request: usize,
    /// A round whose token a window already accepted: it runs nothing.
    held: bool,
    /// The window's own tokens, from `position`: its real rows.
    tokens: [u32; MAX_PREFILL],
    rows: usize,
    position: u32,
    /// A prompt round, and whether it is the prompt's last.
    prompt: bool,
    last: bool,
    /// The draft-head template that follows the window: a draft-prompt
    /// (`kind` 2) after a prompt round, a draft (`kind` 3) after a decode
    /// window. Its rows, and the window template's.
    head: Option<(u32, u32)>,
    span: u64,
    /// The rendezvous: whether the Program has one (a window with a commit
    /// or a draft head after it), the value both flags take, and whether
    /// the owner has answered it. A round without one is judged at retire.
    meet: bool,
    value: u32,
    decided: bool,
    /// What the window keeps: its first token, then the ones the engine's
    /// next rounds answer from the Request's sequence.
    emitted: [u32; MAX_PREFILL],
    emitted_count: usize,
    /// Every row's pick as the verdict read it, before the draft head ran.
    picks: [u32; MAX_PREFILL],
    /// A slot window: each state slot's Request, position and token.
    slots: bool,
    banks: [Option<(usize, u32, u32)>; MAX_SLOTS],
    /// A prefill forward's publication runs: this round's slice, and whether
    /// it is the last, which is the one that advances the Request and
    /// publishes a token.
    packets: (u32, u32),
    final_run: bool,
    /// A decode window whose drafts are the prompt lookup's, its match
    /// length, and when the round was built: the draft policy learns from
    /// each window's accepted drafts and its time (`policy::draft`).
    lookup: bool,
    lookup_match: usize,
    started: u64,
}

/// State slots a slot window runs (the Image's `Live::slots`).
const MAX_SLOTS: usize = 4;

/// Lookup drafts the draft policy wrote for a Request's next window, at
/// the position that window feeds.
#[derive(Clone, Copy, Debug)]
struct Lookup {
    request: usize,
    at: u32,
    tokens: [u32; MAX_WINDOW],
    count: usize,
    matched: usize,
}

/// Inline storage for captured/device-less requests. Native requests use
/// context-sized slices in the activation's charged argument Object.
const MAX_PROMPT: usize = 8192;
/// The policy owner registers this writer between rounds. The mechanism
/// supplies source eligibility and only consumes the returned split table.
pub(crate) type JoinWriter = fn(
    &[i32],
    &[bool],
    &[bool],
    u32,
    usize,
    &mut [u32],
) -> Result<modelos_core::model::join::Strategy>;

/// Flash's model-owned runtime, retained in the charged argument frame.
pub(crate) struct FlashSlot<'a> {
    activation_id: u64,
    composition: Option<Composition<'a>>,
    native_execution: Option<NativeExecutionFrame<'a>>,
    join_writer: JoinWriter,
    state_banks: [Option<&'a modelos_core::image::BankBinding<'a>>; MAX_REQUESTS],
    resident: Option<ResidentSources<'a, 'a>>,
    /// The context's own parsed model, borrowed: one parse of the Image
    /// serves both the activation port and this runtime.
    model: Option<&'a Model<'a>>,
    /// The OS's sampled-output cells, bound once at activation: a retained
    /// coherent RAM Object the graph's output role writes into. `None` until
    /// `initialize_output`, which is what `retire(publish)` needs.
    output: Option<Readback<'a>>,
    /// The virtual address the Image's `out` role starts at; the graph
    /// writes this round's tokens there, one i64 per row.
    output_address: u64,
    /// The device this round submits to. A graph Image carries its own
    /// program banks but no channel; the owner binds one at activation, so
    /// this is `None` until then and `device_mut` says so.
    device: Option<GpuDevice<'a, 'a>>,
    requests: [Option<Request<'a>>; MAX_REQUESTS],
    /// The longest prompt and the request count this slot admits. They come
    /// from the Image (its context, `slots.count`) at `load`; before a model is
    /// bound they are the storage's own, which is what a device-less slot can
    /// honestly promise.
    longest_prompt: usize,
    request_capacity: usize,
    prepared: Option<Forward<'a>>,
    /// The planner's stage list for a round this slot builds itself, at the
    /// model-visible bound so no allocation is needed. `Forward` borrows it,
    /// so it outlives every published node.
    stages: [Stage; MAX_STAGES],
    /// One walk per `Layer::Expert` stage, in stage order; a geometry has at
    /// most one Expert stage per layer.
    walks: [Expert; MAX_LAYERS],
    serial: u64,
    /// The one recorder's inputs, bound at activation: the activation's
    /// registry, its command and descriptor staging, and every mapping it
    /// retains, the banks at their alias VAs among them. A bound slot's round
    /// is the captured template for its rows, compiled from these.
    registry: Option<Registry<'a>>,
    storage: Option<Storage<'a>>,
    mappings: &'a [&'a Mapping],
    pool_mappings: Option<&'a core::cell::Cell<&'a [&'a Mapping]>>,
    /// The round's compiled Program, held until its Step drains.
    program: Option<Compiled<'a, 'a>>,
    /// Two real pass owners, each retaining its own charged command storage.
    /// A bank change replaces that pass after all earlier readers drained.
    mtp_programs: [Option<Compiled<'a, 'a>>; 2],
    mtp_storage: [Option<Storage<'a>>; 2],
    /// Owner passes that found this round's Program still running; at a few
    /// counts the slot names its last completed launch.
    passes: u64,
    /// The CPU rings the activation gave this slot, device 1 of the round's
    /// Step: the walk's, where each round's per-layer walks run
    /// (`flash::walk`), and the helpers', which compute the CPU share with
    /// it (`walk::ASSIST`).
    cpu: Option<CpuRings<'a>>,
    /// Rounds with walks this slot has prepared: each round's walk and
    /// helper Ops name it.
    walk_round: u32,
    /// The context's reader of missed Expert blobs, served once a pass.
    filler: Option<&'a super::walk::Filler>,
    /// Whether a round has run since the activation: the first keeps the
    /// captured slot tables (`round_copies`) and clears the round flags.
    uploaded: core::cell::Cell<bool>,
    native: Option<prompt::PromptRound<'a>>,
    /// The round in flight, from `prepare_template` to `retire`.
    round: Option<Round>,
    /// The draft table (`policy::DraftTable`): the last one-Request
    /// window's outcome for the draft policy, and the lookup drafts it
    /// wrote for the next window.
    draft_outcome: Option<modelos_core::engine::policy::DraftOutcome>,
    lookup: Option<Lookup>,
    /// The round the `batch` hook planned for the Step being built.
    planned: modelos_core::engine::policy::StepRound,
    /// One-Request windows retired, over which the placement policy's
    /// `PcieAuto` reads the CPU pool's rate.
    alone_windows: u64,
    conversation: Option<checkpoints::cache::ConversationCache<'a>>,
    restore_needed: Option<checkpoints::save::ConversationCheckpoint>,
    restore_step: Option<checkpoint_runtime::RestoreStep<'a>>,
}

/// A Flash slot's CPU device: the walk's ring (0) and one ring a helper. A
/// walk Op goes to the walk's ring; a helper's Op (`walk::ASSIST`, its index
/// in `args` bits 48 up) to that helper's ring. Every ring has one slot, so a
/// helper's round Op holds its AP until the round's last step.
pub(crate) struct CpuRings<'a> {
    rings: [Option<modelos_core::engine::CpuDevice<'a, 1>>; 1 + super::walk::MAX_HELPERS],
    poll: usize,
}
impl<'a> CpuRings<'a> {
    fn new(walk: modelos_core::engine::CpuDevice<'a, 1>) -> Self {
        let mut rings = [const { None }; 1 + super::walk::MAX_HELPERS];
        rings[0] = Some(walk);
        Self { rings, poll: 0 }
    }
    fn helpers(&self) -> usize {
        self.rings[1..].iter().take_while(|r| r.is_some()).count()
    }
}
impl modelos_core::engine::Device for CpuRings<'_> {
    fn post(
        &mut self,
        ticket: modelos_core::engine::Ticket,
        op: &Op<'_>,
        batch: &[Work],
    ) -> Result<modelos_core::engine::Posted> {
        let ring = match *op {
            Op::Cpu { kernel, args, .. } if kernel == super::walk::ASSIST => {
                1 + (args >> 48) as usize
            }
            _ => 0,
        };
        self.rings
            .get_mut(ring)
            .and_then(Option::as_mut)
            .ok_or(Error::Invalid)?
            .post(ticket, op, batch)
    }
    fn poll(&mut self) -> Result<Option<modelos_core::engine::Completion>> {
        let n = self.rings.len();
        for offset in 0..n {
            let i = (self.poll + offset) % n;
            if let Some(ring) = self.rings[i].as_mut() {
                if let Some(completion) = ring.poll()? {
                    self.poll = (i + 1) % n;
                    return Ok(Some(completion));
                }
            }
        }
        Ok(None)
    }
}

/// The copies a round can start with: one per VRAM-tier bank (the Image has
/// 258), or one per slot state range.
pub const MAX_COPIES: usize = 512;

/// The most chunk rows one composed MTP Program drafts. Strata's drafter runs
/// its groups one after another on one stream; a 32,768-row chunk's groups do
/// not fit one Submission's push words, so the owner records them as several
/// Programs of at most this many rows, in the same order.
pub(crate) const MTP_ROWS: u32 = 4096;

/// The node a round's `n`th Op waits on: the one before it.
///
/// A `Node` borrows its predecessors and the Step copies nodes by value, so
/// this table is static and as long as the owner's own node bound.
static PREDECESSORS: [[u16; 1]; ROUND_NODES] = predecessors();

const fn predecessors() -> [[u16; 1]; ROUND_NODES] {
    let mut table = [[0u16; 1]; ROUND_NODES];
    let mut index = 1;
    while index < ROUND_NODES {
        table[index][0] = (index - 1) as u16;
        index += 1;
    }
    table
}

/// One walk per `Layer::Expert` stage, in stage order.
fn walk_count(stages: &[Stage]) -> usize {
    stages
        .iter()
        .filter(|stage| matches!(stage.kind, super::Layer::Expert))
        .count()
}

/// The CPU view of `bytes` at the Image VA `va`: a RAM bank the activation
/// mapped there in place (one of `mappings`), through its Object's direct-map
/// alias.
fn ram_view(mappings: &[&Mapping], va: u64, bytes: u64) -> Result<*mut u8> {
    let mapping = mappings
        .iter()
        .find(|m| {
            va >= m.virtual_address()
                && va - m.virtual_address() < m.bytes()
                && bytes <= m.bytes() - (va - m.virtual_address())
        })
        .ok_or(Error::Invalid)?;
    let offset = mapping.object_offset() + (va - mapping.virtual_address());
    let base = unsafe {
        modelos_core::platform::objects::ram_cpu_address(mapping.object(), offset + bytes)
    };
    if base.is_null() {
        return Err(Error::Invalid);
    }
    Ok(unsafe { base.add(offset as usize) })
}

/// One class's whole staging mapping (`flash_residency`), holding its
/// VRAM-tier banks' initial content in RAM. A RAM-tier alias identifies that
/// class's Object; the whole mapping starts at Object offset zero. The other
/// class need not have RAM-tier aliases for this lookup to succeed.
fn staging<'m>(
    class: &modelos_core::image::Tensors<'_>,
    mappings: &[&'m Mapping],
) -> Option<&'m Mapping> {
    let mut arena = None;
    for b in 0..class.banks() {
        let bank = class.bank(b).ok()?;
        if bank.tier != 0 {
            continue;
        }
        let va = class.alias(bank.alias).ok()?.va;
        if let Some(m) = mappings.iter().find(|m| m.virtual_address() == va) {
            arena = Some(m.object());
            break;
        }
    }
    let arena = arena?;
    let last = class.banks().checked_sub(1)?;
    let end = modelos_core::image::bank_base(class, last).ok()? + class.bank(last).ok()?.bytes;
    mappings
        .iter()
        .copied()
        .find(|m| m.object() == arena && m.object_offset() == 0 && m.bytes() >= end)
}

/// For `bytes` at `va` inside a VRAM-tier bank (`tier` 1), the GPU address of
/// that bank's initial content in its staging arena; `None` for any other VA.
fn staging_address(
    model: &super::Model<'_>,
    mappings: &[&Mapping],
    va: u64,
    bytes: u64,
) -> Option<u64> {
    let image = model.image();
    for tensors in [&image.tensors, image.controls()] {
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b).ok()?;
            if bank.tier != 1 {
                continue;
            }
            for a in 0..bank.aliases {
                let alias = tensors.alias(bank.alias + a).ok()?;
                if va >= alias.va && bytes <= bank.bytes && va - alias.va <= bank.bytes - bytes {
                    let base = modelos_core::image::bank_base(tensors, b).ok()?;
                    return Some(
                        staging(tensors, mappings)?.virtual_address() + base + (va - alias.va),
                    );
                }
            }
        }
    }
    None
}

/// A CPU pointer to `bytes` at `va`: the bank itself where it is in RAM, the
/// RAM copy of a bank the activation placed in VRAM. Only the walk's
/// residency table is written through a copy, before the activation
/// copies it up (`walk::mark_misses`).
pub(crate) fn host_view(
    model: &super::Model<'_>,
    mappings: &[&Mapping],
    va: u64,
    bytes: u64,
) -> Result<*mut u8> {
    ram_view(mappings, va, bytes).or_else(|_| {
        let at = staging_address(model, mappings, va, bytes).ok_or(Error::Invalid)?;
        ram_view(mappings, at, bytes)
    })
}

/// Whether `bytes` at `va` lie in a VRAM-tier bank the activation placed in
/// VRAM (its alias maps VRAM, which no CPU view reaches).
fn in_vram(model: &super::Model<'_>, mappings: &[&Mapping], va: u64, bytes: u64) -> bool {
    ram_view(mappings, va, bytes).is_err() && staging_address(model, mappings, va, bytes).is_some()
}

pub(super) use modelos_core::platform::envelope::now_ns;

/// One line to the serial log at once. A round's preparation, its refusal
/// and its fence are rare events, not per-token output.
pub(crate) fn layout_note(label: &[u8], values: &[(&[u8], u64)]) {
    note(label, values)
}
// One rare-event line: the OS's one `note`, with its one formatter and
// buffer (`modelos_core::log::fields`, `NOTE_LINE`).
pub(crate) use modelos_core::log::note;
#[cfg(test)]
use modelos_core::log::{fields as note_line, NOTE_LINE};

/// What a refusal has to be able to hand back: one `Storage`.
///
/// `compile_template` takes the `Storage` by value and consumes it, and
/// `Storage` is not `Clone` because it holds `&mut` slices. Every member
/// that is not `Copy` borrows storage the slot owns for its whole life, so
/// its pointer and length rebuild the same borrow; the `Copy` members are
/// kept whole.
struct Keep<'a> {
    timing: Option<modelos_core::gpu::program::Timing<'a>>,
    descriptors: modelos_core::memory::state::transfer::MappedRange<'a>,
    descriptor_source: Option<modelos_core::memory::state::transfer::MappedRange<'a>>,
    descriptor_bytes: *mut u8,
    descriptor_len: usize,
    push: modelos_core::memory::state::transfer::MappedRange<'a>,
    push_words: *mut u32,
    push_len: usize,
    signal: modelos_core::memory::state::transfer::MappedRange<'a>,
    signal_cpu: &'a core::cell::UnsafeCell<u32>,
    value: u32,
    windows: (u64, u64),
    local: modelos_core::gpu::launch::LocalStorage,
    initialize_context: bool,
}
impl<'a> Keep<'a> {
    fn snapshot(storage: &mut Storage<'a>) -> Self {
        Self {
            timing: storage.timing,
            descriptors: storage.descriptors,
            descriptor_source: storage.descriptor_source,
            descriptor_bytes: storage.descriptor_bytes.as_mut_ptr(),
            descriptor_len: storage.descriptor_bytes.len(),
            push: storage.push,
            push_words: storage.push_words.as_mut_ptr(),
            push_len: storage.push_words.len(),
            signal: storage.signal,
            signal_cpu: storage.signal_cpu,
            value: storage.value,
            windows: (storage.windows.shared, storage.windows.local),
            local: storage.local,
            initialize_context: storage.initialize_context,
        }
    }
    /// The same borrows the moved `Storage` held. Safety: the slot owns this
    /// storage for its whole life and no other borrow of it outlived the
    /// compile, so rebuilding from the recorded pointers restores exactly it.
    unsafe fn restore(&self) -> Storage<'a> {
        Storage {
            timing: self.timing,
            descriptors: self.descriptors,
            descriptor_source: self.descriptor_source,
            descriptor_bytes: core::slice::from_raw_parts_mut(
                self.descriptor_bytes,
                self.descriptor_len,
            ),
            push: self.push,
            push_words: core::slice::from_raw_parts_mut(self.push_words, self.push_len),
            signal: self.signal,
            signal_cpu: self.signal_cpu,
            value: self.value,
            windows: modelos_core::gpu::entry::DriverWindows {
                shared: self.windows.0,
                local: self.windows.1,
            },
            local: self.local,
            initialize_context: self.initialize_context,
        }
    }
}
/// Storage for one Instance's request slots. The admitted count is the Live
/// port's own `slots.count`; this is the array's length, and `load` refuses
/// a Live port whose slot count it cannot hold.
pub(crate) const MAX_REQUESTS: usize = 8;

impl<'a> FlashSlot<'a> {
    /// A slot for the model an admitted context parsed. No device is bound
    /// and nothing is published; `load` is the first thing that can refuse.
    pub(crate) fn new(
        activation_id: u64,
        model: &'a Model<'a>,
        device: GpuDevice<'a, 'a>,
        output: Readback<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        cpu: Option<modelos_core::engine::CpuDevice<'a, 1>>,
        filler: Option<&'a super::walk::Filler>,
        join_writer: JoinWriter,
        composition: Composition<'a>,
        native_execution: NativeExecutionFrame<'a>,
        resident: ResidentSources<'a, 'a>,
        pool_mappings: &'a core::cell::Cell<&'a [&'a Mapping]>,
        state_banks: [Option<&'a modelos_core::image::BankBinding<'a>>; MAX_REQUESTS],
    ) -> Self {
        let conversation = Some(native_execution.conversation().cache());
        Self {
            activation_id,
            composition: Some(composition),
            native_execution: Some(native_execution),
            join_writer,
            state_banks,
            resident: Some(resident),
            model: Some(model),
            output: Some(output),
            output_address: model.live().roles.out.va,
            device: Some(device),
            requests: [const { None }; MAX_REQUESTS],
            longest_prompt: MAX_PROMPT,
            request_capacity: MAX_REQUESTS,
            prepared: None,
            stages: [Stage {
                layer: 0,
                program: 0,
                kind: super::Layer::Gdn,
            }; MAX_STAGES],
            walks: [Expert::EMPTY; MAX_LAYERS],
            serial: 0,
            registry: Some(registry),
            storage: Some(storage),
            mappings,
            pool_mappings: Some(pool_mappings),
            program: None,
            mtp_programs: [None, None],
            mtp_storage: [None, None],
            passes: 0,
            uploaded: core::cell::Cell::new(false),
            round: None,
            native: None,
            draft_outcome: None,
            lookup: None,
            planned: modelos_core::engine::policy::StepRound::Window,
            alone_windows: 0,
            conversation,
            restore_needed: None,
            restore_step: None,
            cpu: cpu.map(CpuRings::new),
            // Rounds go on from the walk's last one: its helpers stop at a
            // round's last step by that count, which a park does not reset.
            walk_round: filler.map_or(0, |f| f.last_round()),
            filler,
        }
    }
    #[cfg(test)]
    pub(crate) fn bind_composition(&mut self, composition: Composition<'a>) {
        self.composition = Some(composition);
    }
    #[cfg(test)]
    pub(crate) fn bind_native_execution(&mut self, frame: NativeExecutionFrame<'a>) {
        self.conversation = Some(frame.conversation().cache());
        self.native_execution = Some(frame);
    }
    pub(crate) fn native_execution(&self) -> Option<&NativeExecutionFrame<'a>> {
        self.native_execution.as_ref()
    }
    #[cfg(test)]
    pub(crate) fn bind_resident_sources(&mut self, resident: ResidentSources<'a, 'a>) {
        self.resident = Some(resident);
    }
    #[cfg(test)]
    fn bind_state_banks(
        &mut self,
        banks: [Option<&'a modelos_core::image::BankBinding<'a>>; MAX_REQUESTS],
    ) {
        self.state_banks = banks;
    }
    fn state_bank(&self, slot: usize) -> Option<&'a modelos_core::image::BankBinding<'a>> {
        self.state_banks.get(slot).copied().flatten()
    }
    #[cfg(test)]
    pub(crate) unsafe fn bind_pool_mappings(
        &mut self,
        mappings: &'a core::cell::Cell<&'a [&'a Mapping]>,
    ) {
        self.pool_mappings = Some(mappings);
    }
    /// A helper's ring, beside the walk's.
    pub(crate) fn add_helper(
        &mut self,
        ring: modelos_core::engine::CpuDevice<'a, 1>,
    ) -> Result<()> {
        let rings = self.cpu.as_mut().ok_or(Error::State)?;
        let (index, free) = rings
            .rings
            .iter_mut()
            .enumerate()
            .skip(1)
            .find(|(_, r)| r.is_none())
            .ok_or(Error::Capacity)?;
        *free = Some(ring);
        note(
            b"ROLE_GRAPH_HELPER ring=",
            &[
                (b"", index as u64),
                (b" round=", u64::from(self.walk_round)),
            ],
        );
        Ok(())
    }
    /// A slot with no device: the state a context holds before activation
    /// binds one, and the state a caller can drive requests through without a
    /// GPU. Only `device_mut` distinguishes it.
    /// The owner polls this round's devices once a pass. A round that runs for
    /// many passes names how far its launches got.
    fn note_waiting(&mut self) {
        if self.serial == 1 && self.program.is_none() && self.native.is_some() {
            self.passes += 1;
            if self.passes.is_power_of_two() {
                if let Some(filler) = self.filler {
                    let f = filler.prompt_input_state();
                    note(
                        b"ROLE_GRAPH_COMPOSED input_wait serial=",
                        &[
                            (b"", self.serial),
                            (b" passes=", self.passes),
                            (b" source=", f[0]),
                            (b" ple_round=", f[1]),
                            (b" ready=", f[2]),
                            (b" quiet=", f[3]),
                            (b" cursor=", f[4]),
                            (b" count=", f[5]),
                            (b" flight=", f[6]),
                            (b" tier_ready=", f[7]),
                        ],
                    );
                }
            }
        }
        if let Some(program) = self.program.as_ref() {
            self.passes += 1;
            if matches!(
                self.passes,
                0x1_0000 | 0x4_0000 | 0x10_0000 | 0x40_0000 | 0x100_0000 | 0x400_0000
            ) {
                // The window's rendezvous words: how far the doorbell rang
                // (seq) and how far the CPU walks answered (flags).
                let roles = &self.model().live().roles;
                let word = |va: u64| {
                    ram_view(self.mappings, va, 4).map_or(u64::MAX, |p| {
                        u64::from(unsafe { p.cast::<u32>().read_volatile() })
                    })
                };
                note(
                    b"ROLE_GRAPH_ROUND waiting serial=",
                    &[
                        (b"", self.serial),
                        (b" passes=", self.passes),
                        (b" completed=", u64::from(program.progress().unwrap_or(0))),
                        (b" kernels=", program.recording().kernels as u64),
                        (
                            b" flight=",
                            self.device
                                .as_ref()
                                .map_or(u64::MAX, |d| d.in_flight() as u64),
                        ),
                        (
                            b" rel=",
                            self.device.as_ref().map_or(0, |d| {
                                let (w, v) = d.release_word();
                                if w.is_null() {
                                    0
                                } else {
                                    (unsafe { core::ptr::read_volatile(w) } as u64) << 32
                                        | u64::from(v)
                                }
                            }),
                        ),
                        (b" ple=", self.model().live().roles.ple.va),
                        (b" seq=", word(roles.seq.va)),
                        (b" flag=", word(roles.flag.va)),
                        (b" flag_a=", word(roles.flag_a.va)),
                        (b" flag_b=", word(roles.flag_b.va)),
                    ],
                );
                // Where the walk is and what the owner has read for it.
                if let Some(filler) = self.filler {
                    let f = filler.state();
                    note(
                        b"ROLE_GRAPH_FILLS requested=",
                        &[
                            (b"", u64::from(f.requested)),
                            (b" filled=", u64::from(f.filled)),
                            (b" layer=", u64::from(f.layer)),
                            (b" count=", u64::from(f.count)),
                            (b" failed=", u64::from(f.failed)),
                            (b" progress=", u64::from(f.progress)),
                            (b" refused=", u64::from(f.refused)),
                            (b" cursor=", u64::from(f.cursor)),
                            (b" reads=", f.reads),
                            (b" site=", u64::from(f.site)),
                            (b" held=", f.held),
                            (b" tier=", u64::from(f.slots)),
                        ],
                    );
                }
            }
        }
    }
    /// The available native window or captured window/prefill capacity.
    /// Composed prompt chunks are offered separately by composed_rows.
    /// A slot with no model keeps the storage's bound.
    fn largest_window(&self) -> Result<u32> {
        let Some(model) = self.model else {
            return Ok(MAX_REQUESTS as u32);
        };
        let graphs = &model.image().graphs;
        // A window's rows are staged into the Live port's own token array,
        // so a window wider than that array cannot run: `stage_inputs` and
        // `stage_slots` refuse a span past it. A prefill template does not
        // read that array at all — the original fills its own `tok_host`
        // from the tokens it is handed (`src/prefill/prefill.cpp`), and its
        // grouping buffers are separate named roles (`prefill:group_ids`,
        // `prefill:group_inputs`, 512 rows' worth on the prefill capture) —
        // so this bound is the *window* port's alone.
        //
        // A prefill template's rows are its own height, not a round's: this
        // is the widest round the Image can run, and `widest_window` is the
        // widest ordinary one.
        let port = u32::try_from(model.live().roles.tok.bytes / 4).unwrap_or(0);
        let native = self
            .native_execution
            .as_ref()
            .map_or(0, |f| f.layout().window.capacity);
        let mut rows = native;
        let mut window = native;
        for index in 0..graphs.count() {
            let template = graphs.get(index).map_err(|_| Error::Invalid)?;
            let fits = template.rows() <= port;
            if template.kind() == modelos_core::image::TEMPLATE_WINDOW {
                window = window.max(template.rows());
                if fits {
                    rows = rows.max(template.rows());
                }
            } else if template.kind() == modelos_core::image::TEMPLATE_PREFILL {
                rows = rows.max(template.rows());
            }
        }
        // Either producer needs a real window capability: mapped native
        // storage, or the captured windows inside the original ports.
        if window == 0 {
            return Err(Error::Invalid);
        }
        if rows == 0 {
            return Err(Error::Capacity);
        }
        Ok(rows)
    }
    /// Ordinary window capacity from the activation's mapped native frame,
    /// or captured templates fitting the original ports. Prompt chunk policy
    /// remains separate from this window width.
    fn widest_window(&self) -> Result<u32> {
        let Some(model) = self.model else {
            return Ok(MAX_REQUESTS as u32);
        };
        let port = u32::try_from(model.live().roles.tok.bytes / 4).unwrap_or(0);
        let graphs = &model.image().graphs;
        let mut rows = self
            .native_execution
            .as_ref()
            .map_or(0, |f| f.layout().window.capacity);
        for index in 0..graphs.count() {
            let template = graphs.get(index).map_err(|_| Error::Invalid)?;
            if template.kind() == modelos_core::image::TEMPLATE_WINDOW && template.rows() <= port {
                rows = rows.max(template.rows());
            }
        }
        if rows == 0 {
            return Err(Error::Capacity);
        }
        Ok(rows)
    }
    /// The CPU view of `bytes` at the Image VA `va`: a RAM bank the activation
    /// mapped there in place, through its Object's direct-map alias.
    fn port(&self, va: u64, bytes: u64) -> Result<*mut u8> {
        host_view(self.model(), self.mappings, va, bytes)
    }
    /// One window's inputs into the Live ports, exactly as the original
    /// Verifier's `stage_inputs` writes them (`src/core/verify.cpp`): each
    /// row's token; its QSA step (`qsa_step_fill`: pos, n_kv = pos + 1,
    /// n_kv / idx_block, min(n_kv, idx_top_k + idx_block - 1)); its position
    /// for every query, KV and indexer head; and the round's flags cleared.
    /// A window runs one sequence, so a round carries one Work. The template
    /// runs `span` rows: the Work's own, then padding rows that continue its
    /// positions with its last token. The commit port keeps the Work's rows
    /// only: the window's own commit kernels (the 6- and 8-row templates end
    /// with them, after copying this port) advance the GDN states, indexer
    /// tails and PLE histories to the last kept row, and a padding row's K/V
    /// cells are written again by the round that reaches them.
    fn stage_inputs(
        &self,
        index: usize,
        start: u32,
        tokens: &[u32],
        span: u64,
        prefilling: bool,
    ) -> Result<Option<crate::flash::program::Rows>> {
        let request = self.requests[index].as_ref().ok_or(Error::State)?;
        let live = self.model().live();
        let roles = &live.roles;
        let shape = live.shape;
        let (heads, kv_heads, index_heads, block, top_k) =
            (shape[0], shape[1], shape[4], shape[6], shape[7]);
        // A window's rows are the Live port's, so `span` may not exceed it. A
        // prefill's rows are not: its packets stage the rows into its own
        // roles and its QMDs read neither `tok` nor `step` nor `pos`. Those
        // three writes are therefore the window's alone; a prefill still
        // clears the round's flags and its missed-Expert output.
        let max_t = roles.tok.bytes / 4;
        let rows = tokens.len() as u64;
        if rows == 0
            || rows > span
            || block == 0
            || (!prefilling && span > max_t)
            || roles.commit.bytes < 40
            || roles.step.bytes < max_t * 16
            || roles.pos.bytes < max_t * (heads + kv_heads + index_heads) * 4
        {
            return Err(Error::Invalid);
        }
        let last = tokens[tokens.len() - 1];
        if !prefilling {
            let tok: *mut i32 = self.port(roles.tok.va, max_t * 4)?.cast::<i32>();
            let step: *mut i32 = self.port(roles.step.va, max_t * 16)?.cast::<i32>();
            let pos: *mut i32 = self
                .port(roles.pos.va, max_t * (heads + kv_heads + index_heads) * 4)?
                .cast::<i32>();
            for t in 0..span {
                let at = u64::from(start) + t;
                let token = if t < rows { tokens[t as usize] } else { last };
                let n_kv = at + 1;
                unsafe {
                    tok.add(t as usize).write_volatile(token as i32);
                    for (k, value) in [at, n_kv, n_kv / block, n_kv.min(top_k + block - 1)]
                        .into_iter()
                        .enumerate()
                    {
                        step.add((t * 4) as usize + k).write_volatile(value as i32);
                    }
                    for h in 0..heads {
                        pos.add((t * heads + h) as usize).write_volatile(at as i32);
                    }
                    let keys = pos.add((max_t * heads) as usize);
                    for h in 0..kv_heads {
                        keys.add((t * kv_heads + h) as usize)
                            .write_volatile(at as i32);
                    }
                    let indexer = keys.add((max_t * kv_heads) as usize);
                    for h in 0..index_heads {
                        indexer
                            .add((t * index_heads + h) as usize)
                            .write_volatile(at as i32);
                    }
                }
            }
        }
        // {n_keep, n_keep - 1, positions[8]}: the kept rows' positions, -1
        // past them (Strata's `commit`).
        let commit = self.port(roles.commit.va, 40)?.cast::<i32>();
        unsafe {
            commit.write_volatile(rows as i32);
            commit.add(1).write_volatile(rows as i32 - 1);
            for t in 0..8u64 {
                let at = if t < rows {
                    (u64::from(start) + t) as i32
                } else {
                    -1
                };
                commit.add(2 + t as usize).write_volatile(at);
            }
        }
        for role in [
            roles.seq,
            roles.flag,
            roles.flag_a,
            roles.flag_b,
            roles.plan_err,
        ] {
            unsafe { self.port(role.va, 4)?.cast::<u32>().write_volatile(0) };
        }
        // A missed Expert the walk does not compute contributes nothing.
        unsafe {
            core::ptr::write_bytes(
                self.port(roles.ymiss.va, roles.ymiss.bytes)?,
                0,
                roles.ymiss.bytes as usize,
            )
        };
        // The window's PLE rows, each token with its two predecessors, for
        // the owner to read into the `ple` port before layer 0's walk returns
        // (Strata `Verifier::stage_batch`: `ngram_rows`, then `gather_batch`).
        // A predecessor is the prompt's token or one the Request emitted
        // (recorded when its round was staged); past the sequence the
        // array holds, it reads as missing.
        // A Prefill template names neither the `ple` port nor the window's
        // token ports: its own publications stage its rows (measured on the
        // 505- and 512-row templates: 0 of 163,296 and 0 of 165,528 QMD
        // words fall inside the Live `ple` range). Staging the port for a
        // prefill is therefore both needless and impossible: `ple` is the
        // window's 8 rows (81,920 B at 16 heads x 160 x 4 B), and a 158-row
        // round refused there (`prepare_error site=7 code=0`) before its own
        // rows were ever staged.
        if let Some(filler) = self.filler.filter(|_| !prefilling) {
            use super::{ple, walk::MAX_ROWS};
            let position = u64::from(start);
            let token_at = |q: i64| -> i32 {
                if q < 0 || q as usize >= request.prompt.len() {
                    -1
                } else if (q as u64) >= position && (q as u64) < position + rows {
                    tokens[(q as u64 - position) as usize] as i32
                } else if (q as usize) < request.count || (q as u64) < position {
                    request.prompt[q as usize] as i32
                } else {
                    -1
                }
            };
            let bytes = rows * (ple::HEADS * ple::HEAD_DIM * 4) as u64;
            // A window's PLE rows are bounded by its miss plan's row cap; a
            // prefill's are the round's own rows, up to the widest template.
            let cap = if prefilling { MAX_PREFILL } else { MAX_ROWS };
            if rows as usize > cap || roles.ple.bytes < bytes {
                return Err(Error::Invalid);
            }
            let mut staged = [0u32; MAX_PREFILL * ple::HEADS];
            for t in 0..rows as usize {
                let at = (position + t as u64) as i64;
                let mut out = [0u32; ple::HEADS];
                ple::rows(token_at(at), [token_at(at - 2), token_at(at - 1)], &mut out);
                staged[t * ple::HEADS..(t + 1) * ple::HEADS].copy_from_slice(&out);
            }
            filler.begin_ple(
                &staged[..rows as usize * ple::HEADS],
                self.port(roles.ple.va, bytes)?.cast(),
            )?;
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        // A prefill's rows: the template's publications copy one 4-byte word
        // each from a ring the Image does not map, so the round carries them
        // in its own staging and each publication's source is rewritten to it.
        // The round's rows: a contiguous 4-byte word a row, which the
        // publications' rewritten sources read. The plan's own cache array
        // is the capture's 16-slot ring (`sizes[7]` = `staging_cap * 8` =
        // 128 B), so it holds 16 rows and a 505-row prefill does not fit it.
        // The Live `ple` port does, and a prefill template reads none of it:
        // 0 of 163,296 and 0 of 165,528 QMD words fall in its range, the
        // same measurement that let the window's PLE staging be skipped. So
        // that port is this round's staging ground while it runs.
        let bytes = rows * 4;
        let cache = roles.ple.va;
        if roles.ple.bytes < bytes {
            return Err(Error::Capacity);
        }
        unsafe {
            core::ptr::copy_nonoverlapping(
                tokens.as_ptr(),
                self.port(cache, bytes)?.cast::<u32>(),
                rows as usize,
            );
        }
        // The replayed packets' trailing waits read this word. It sits past
        // the rows, in the same port, and is raised to the run's highest
        // completion count before the submission: the capture's driver wrote
        // each publication's count before submitting it, and every row of a
        // run is staged by the time the run posts.
        let wait_at = cache + bytes;
        if roles.ple.bytes < bytes + 4 {
            return Err(Error::Capacity);
        }
        unsafe { *self.port(wait_at, 4)?.cast::<u32>() = 0 };
        Ok(Some(crate::flash::program::Rows {
            at: cache,
            count: rows as u32,
            wait_at,
        }))
    }
    /// The Image's payload spans inside slot 0's state ranges, each as its
    /// VA and length, in one fixed order (bank, span, range).
    fn slot_payload(&self, mut each: impl FnMut(u64, u64) -> Result<()>) -> Result<()> {
        use modelos_core::image::Initialization;
        let tensors = &self.model().image().tensors;
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b).map_err(|_| Error::Invalid)?;
            let base = tensors.alias(bank.alias).map_err(|_| Error::Invalid)?.va;
            for s in bank.first..bank.first + bank.count {
                let span = tensors.initialization(s).map_err(|_| Error::Invalid)?;
                if !matches!(span.source, Initialization::Payload(_)) {
                    continue;
                }
                self.model().visit_state_ranges(0, |range| {
                    let lo = (base + span.offset).max(range.canonical);
                    let hi = (base + span.offset + span.bytes).min(range.canonical + range.bytes);
                    if lo < hi {
                        each(lo, hi - lo)?;
                    }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }
    /// The copies a round starts with, into `copies`, and how many.
    ///
    /// The activation copied the VRAM-tier banks it placed in VRAM up from
    /// their initial content in the staging arena (tier 1: the capture's
    /// device allocations, 6.5 GiB in all; `Upload::new_cache`). A
    /// `moved` Request's state goes from one state slot to another (a slot's
    /// ranges to another's, the Image's own slot layout). A state slot a
    /// Request starts in (`reset`) is put back to its initial content: zero,
    /// plus the captured tables inside its ranges (ranges 1 to 3 hold 2.4 MiB,
    /// such as the `[0, 1, 2, ...]` map at the start of range 1; every slot's
    /// are the same). A range in VRAM is copied from the staging arena; a
    /// range in RAM is zeroed and gets its tables back from the copy the
    /// first round kept. Zeroing those tables too made two runs of one prompt
    /// differ from the first QSA layer on (`graph-native-route-r63` to `r72`).
    fn round_copies(
        &self,
        moved: Option<(usize, usize)>,
        reset: &[usize],
        copies: &mut [(u64, u64, u64)],
    ) -> Result<usize> {
        let mut n = 0usize;
        let mut push = |source: Option<u64>, to: u64, bytes: u64| -> Result<()> {
            let from = source.ok_or(Error::Invalid)?;
            *copies.get_mut(n).ok_or(Error::Capacity)? = (from, to, bytes);
            n += 1;
            Ok(())
        };
        let model = self.model();
        if let Some(state) = model.native_state() {
            if let Some((from, to)) = moved {
                let (a, b) = (state.bank(from as u32)?, state.bank(to as u32)?);
                for index in 0..a.ranges() {
                    let (a, b) = (
                        a.range(index).map_err(|_| Error::Invalid)?,
                        b.range(index).map_err(|_| Error::Invalid)?,
                    );
                    push(Some(a.selected), b.selected, a.bytes)?;
                }
            }
            for &bank in reset {
                n += state.reset_copies(bank as u32, &mut copies[n..])?;
            }
            return Ok(n);
        }
        if !self.uploaded.get() {
            self.keep_tables()?;
        }
        if let Some((from, to)) = moved {
            let (a, b) = (
                model.slot_schema(from as u32)?,
                model.slot_schema(to as u32)?,
            );
            for r in 0..a.ranges() {
                let (x, y) = (
                    a.range(r).map_err(|_| Error::Invalid)?,
                    b.range(r).map_err(|_| Error::Invalid)?,
                );
                push(Some(x.selected), y.selected, x.bytes)?;
            }
        }
        // A range in VRAM is copied back from its staging; a range in RAM is
        // reset in place, a re-activation's among them.
        for &k in reset {
            model.visit_state_ranges(k as u32, |range| {
                if in_vram(model, self.mappings, range.selected, range.bytes) {
                    push(
                        staging_address(model, self.mappings, range.selected, range.bytes),
                        range.selected,
                        range.bytes,
                    )?;
                } else {
                    self.reset_in_place(range.selected, range.canonical, range.bytes)?;
                }
                Ok(())
            })?;
        }
        Ok(n)
    }
    /// Keep the captured tables inside slot 0's ranges, before any round
    /// writes them, for the ranges a Request's start resets in place.
    fn keep_tables(&self) -> Result<()> {
        #[cfg(feature = "kernel")]
        {
            use modelos_core::platform::objects::RamBuffer;
            let filler = self.filler.ok_or(Error::State)?;
            let tables = unsafe { &mut *filler.tables.get() };
            if tables.is_some() {
                return Ok(());
            }
            let mut total = 0u64;
            self.slot_payload(|_, bytes| {
                total += bytes;
                Ok(())
            })?;
            let buffer =
                unsafe { RamBuffer::allocate(2, total.max(1).next_multiple_of(4096), 4096) }
                    .map_err(|_| Error::Capacity)?;
            let mut at = 0u64;
            self.slot_payload(|va, bytes| {
                let from = self.port(va, bytes)?;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        from,
                        buffer.pointer().add(at as usize),
                        bytes as usize,
                    )
                };
                at += bytes;
                Ok(())
            })?;
            *tables = Some(buffer);
        }
        Ok(())
    }
    /// Zero one state slot's range in RAM (at `va`; slot 0's is at
    /// `canonical`) and put its captured tables back.
    fn reset_in_place(&self, va: u64, canonical: u64, bytes: u64) -> Result<()> {
        let at = self.port(va, bytes)?;
        unsafe { core::ptr::write_bytes(at, 0, bytes as usize) };
        #[cfg(feature = "kernel")]
        {
            let filler = self.filler.ok_or(Error::State)?;
            let tables = unsafe { &*filler.tables.get() }
                .as_ref()
                .ok_or(Error::State)?
                .pointer();
            let mut kept = 0u64;
            self.slot_payload(|span, n| {
                if span >= canonical && span + n <= canonical + bytes {
                    let to = self.port(va + (span - canonical), n)?;
                    unsafe {
                        core::ptr::copy_nonoverlapping(tables.add(kept as usize), to, n as usize)
                    };
                }
                kept += n;
                Ok(())
            })?;
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    /// A slot window's inputs (the window-slots template: state slot s runs
    /// row s; rows past the slots run a spare session): each slot's token
    /// and position, its PLE rows from its own Request's sequence, and the
    /// commit, one row a slot. Every slot clone of the commit keeps one row
    /// (`keep` and `index` are shared words) and appends the indexer key at
    /// its own position (`positions[s]`, -1 for a slot with no Request), as
    /// the old engine's slot windows staged it (`357c0e87`); the slot ports
    /// past the commit port carry the same per slot.
    fn stage_slots(&self, banks: &[Option<(usize, u32, u32)>; MAX_SLOTS], span: u64) -> Result<()> {
        let live = self.model().live();
        let roles = &live.roles;
        let shape = live.shape;
        let (heads, kv_heads, index_heads, block, top_k) =
            (shape[0], shape[1], shape[4], shape[6], shape[7]);
        let max_t = roles.tok.bytes / 4;
        if span > max_t
            || (MAX_SLOTS as u64) > span
            || block == 0
            || roles.commit.bytes < 40
            || roles.step.bytes < max_t * 16
            || roles.pos.bytes < max_t * (heads + kv_heads + index_heads) * 4
        {
            return Err(Error::Invalid);
        }
        let tok = self.port(roles.tok.va, max_t * 4)?.cast::<i32>();
        let step = self.port(roles.step.va, max_t * 16)?.cast::<i32>();
        let pos = self
            .port(roles.pos.va, max_t * (heads + kv_heads + index_heads) * 4)?
            .cast::<i32>();
        for t in 0..span {
            let (token, at) = match banks.get(t as usize).copied().flatten() {
                Some((_, position, token)) => (token, u64::from(position)),
                None => (0, 0),
            };
            let n_kv = at + 1;
            unsafe {
                tok.add(t as usize).write_volatile(token as i32);
                for (k, value) in [at, n_kv, n_kv / block, n_kv.min(top_k + block - 1)]
                    .into_iter()
                    .enumerate()
                {
                    step.add((t * 4) as usize + k).write_volatile(value as i32);
                }
                for h in 0..heads {
                    pos.add((t * heads + h) as usize).write_volatile(at as i32);
                }
                let keys = pos.add((max_t * heads) as usize);
                for h in 0..kv_heads {
                    keys.add((t * kv_heads + h) as usize)
                        .write_volatile(at as i32);
                }
                let indexer = keys.add((max_t * kv_heads) as usize);
                for h in 0..index_heads {
                    indexer
                        .add((t * index_heads + h) as usize)
                        .write_volatile(at as i32);
                }
            }
        }
        let commit = self.port(roles.commit.va, 40)?.cast::<i32>();
        unsafe {
            commit.write_volatile(1);
            commit.add(1).write_volatile(0);
            for t in 0..8usize {
                let at = banks
                    .get(t)
                    .copied()
                    .flatten()
                    .map_or(-1, |(_, p, _)| p as i32);
                commit.add(2 + t).write_volatile(at);
            }
        }
        let slots = live.slots;
        if slots.port_bytes >= MAX_SLOTS as u64 * 64 {
            let ports = self
                .port(slots.port_va, MAX_SLOTS as u64 * 64)?
                .cast::<i32>();
            for (s, bank) in banks.iter().enumerate() {
                unsafe {
                    let port = ports.add(s * 16);
                    port.write_volatile(1);
                    port.add(1).write_volatile(0);
                    port.add(2)
                        .write_volatile(bank.map_or(-1, |(_, p, _)| p as i32));
                    for k in 3..10 {
                        port.add(k).write_volatile(-1);
                    }
                }
            }
        }
        for role in [
            roles.seq,
            roles.flag,
            roles.flag_a,
            roles.flag_b,
            roles.plan_err,
        ] {
            unsafe { self.port(role.va, 4)?.cast::<u32>().write_volatile(0) };
        }
        unsafe {
            core::ptr::write_bytes(
                self.port(roles.ymiss.va, roles.ymiss.bytes)?,
                0,
                roles.ymiss.bytes as usize,
            )
        };
        if let Some(filler) = self.filler {
            use super::{ple, walk::MAX_ROWS};
            let bytes = MAX_SLOTS as u64 * (ple::HEADS * ple::HEAD_DIM * 4) as u64;
            if MAX_SLOTS > MAX_ROWS || roles.ple.bytes < bytes {
                return Err(Error::Invalid);
            }
            let mut staged = [0u32; MAX_ROWS * ple::HEADS];
            for (s, bank) in banks.iter().enumerate() {
                let mut out = [0u32; ple::HEADS];
                match bank {
                    Some((r, position, token)) => {
                        let request = self.requests[*r].as_ref().ok_or(Error::State)?;
                        let at = |q: i64| -> i32 {
                            if q < 0 || q as usize >= request.prompt.len() {
                                -1
                            } else {
                                request.prompt[q as usize] as i32
                            }
                        };
                        let p = i64::from(*position);
                        ple::rows(*token as i32, [at(p - 2), at(p - 1)], &mut out);
                    }
                    None => ple::rows(0, [-1, -1], &mut out),
                }
                staged[s * ple::HEADS..(s + 1) * ple::HEADS].copy_from_slice(&out);
            }
            filler.begin_ple(
                &staged[..MAX_SLOTS * ple::HEADS],
                self.port(roles.ple.va, bytes)?.cast(),
            )?;
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    /// The template of `kind` with exactly `rows` rows.
    /// The narrowest `window-slots` template that holds one row of each state
    /// slot; a Request a row, so at least `MAX_SLOTS` rows.
    fn slots_template(&self) -> Option<u32> {
        let graphs = &self.model().image().graphs;
        (0..graphs.count())
            .filter(|&i| {
                graphs.get(i).is_ok_and(|t| {
                    t.kind() == modelos_core::image::TEMPLATE_WINDOW_SLOTS
                        && t.rows() >= MAX_SLOTS as u32
                })
            })
            .min_by_key(|&i| graphs.get(i).map_or(u32::MAX, |t| t.rows()))
    }
    fn template_of(&self, kind: u32, rows: u32) -> Option<u32> {
        let graphs = &self.model().image().graphs;
        (0..graphs.count()).find(|&i| {
            graphs
                .get(i)
                .is_ok_and(|t| t.kind() == kind && t.rows() == rows)
        })
    }
    /// Where a window template's commit starts: its first launch whose
    /// constants name the Live `commit` port (the copy the commit reads),
    /// 1-based, or `None` for a window with no commit of its own (one row
    /// commits inside its graph); and the template's launch count.
    fn commit_launch(&self, index: u32) -> Result<(Option<u32>, u32)> {
        let model = self.model();
        let template = model
            .image()
            .graphs
            .get(index)
            .map_err(|_| Error::Invalid)?;
        let commit = model.live().roles.commit;
        let count = template.qmds();
        let live = |q: u32| -> Result<Option<[u32; 96]>> {
            let words = template.qmd(q).map_err(|_| Error::Invalid)?.words;
            Ok(
                (words[39] != 0 && words[40] & 0xffff != 0 && words[41] & 0xffff != 0)
                    .then_some(words),
            )
        };
        // How many launches the template has, counted once: a launch is one
        // QMD with a nonzero grid. Counting what follows a candidate with a
        // second full scan of the QMDs made finding the commit quadratic in a
        // template's length, which a prefill's 165,528 QMDs cannot afford.
        let mut launches = 0u32;
        for q in 0..count {
            if live(q)?.is_some() {
                launches += 1;
            }
        }
        let mut local = 0u32;
        for rank in 0..count {
            let Some(q) = rank_scan(rank, count)
                .find(|&q| template.rank(q).map(|r| r == rank).unwrap_or(false))
            else {
                continue;
            };
            let Some(words) = live(q)? else { continue };
            local += 1;
            let cb0 = (u64::from(words[42]) | (u64::from(words[43] & 0x7ffff) << 32)) << 6;
            let size = u64::from(words[43] >> 19) << 4;
            let Ok(at) = self.port(cb0, size.max(8)) else {
                continue;
            };
            let words =
                unsafe { core::slice::from_raw_parts(at.cast::<u64>(), (size / 8) as usize) };
            if words
                .iter()
                .any(|&v| v >= commit.va && v < commit.va + commit.bytes)
            {
                return Ok((Some(local), launches));
            }
        }
        Ok((None, launches))
    }
    /// The round's two rendezvous words: the last page of the Live ports'
    /// bank, past every span the Image declares and every port in it
    /// (forward at its start, verdict 64 bytes on). Each as its GPU mapping
    /// and offset, and its CPU word.
    fn flags(&self) -> Result<[(&'a Mapping, u64, &'a core::sync::atomic::AtomicU32); 2]> {
        let model = self.model();
        let tensors = &model.image().tensors;
        let roles = model.live().roles;
        let mut found = None;
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b).map_err(|_| Error::Invalid)?;
            let base = tensors.alias(bank.alias).map_err(|_| Error::Invalid)?.va;
            if roles.tok.va >= base && roles.tok.va < base + bank.bytes {
                let mut end = 0;
                for s in bank.first..bank.first + bank.count {
                    let span = tensors.initialization(s).map_err(|_| Error::Invalid)?;
                    end = end.max(span.offset + span.bytes);
                }
                for port in roles.iter().chain(model.live().draft.ports.iter()) {
                    if port.va >= base && port.va < base + bank.bytes {
                        end = end.max(port.va + port.bytes - base);
                    }
                }
                let page = bank.bytes.checked_sub(4096).ok_or(Error::Invalid)?;
                if bank.tier != 0 || end > page {
                    return Err(Error::Invalid);
                }
                found = Some(base + page);
            }
        }
        let at = found.ok_or(Error::Invalid)?;
        let mut out = [None, None];
        for (i, va) in [at, at + 64].into_iter().enumerate() {
            let mapping = self
                .mappings
                .iter()
                .copied()
                .find(|m| va >= m.virtual_address() && va + 4 <= m.virtual_address() + m.bytes())
                .ok_or(Error::Invalid)?;
            let cpu = unsafe { &*self.port(va, 4)?.cast::<core::sync::atomic::AtomicU32>() };
            out[i] = Some((mapping, va - mapping.virtual_address(), cpu));
        }
        Ok([out[0].ok_or(Error::Invalid)?, out[1].ok_or(Error::Invalid)?])
    }
    /// The draft head's ports for its template of `kind` over `rows` rows
    /// from `position`, as Strata's `MtpDrafter` stages them: row t's token
    /// (the one after the window's row t) and cell; for a draft (`kind` 3),
    /// draft 0's cell `position + a` and draft j's `position + a + j`, the
    /// drafts cleared, and the row the drafts start from (`a`).
    fn stage_head(
        &self,
        kind: u32,
        rows: u32,
        position: u32,
        a: u32,
        tokens: &[u32],
    ) -> Result<usize> {
        let live = self.model().live();
        let d = live.draft;
        let [tok, step, pos, row, drafts, _] = d.ports;
        let (max_t, heads) = (u64::from(d.max_rows), u64::from(d.heads));
        if tokens.is_empty()
            || u64::from(rows) > max_t
            || tok.bytes < max_t * 4
            || step.bytes < 2 * max_t * 16
            || pos.bytes < 2 * max_t * heads * 4
            || row.bytes < 8
            || drafts.bytes < u64::from(d.max_drafts) * 4
        {
            return Err(Error::Invalid);
        }
        let t = self.port(tok.va, max_t * 4)?.cast::<i32>();
        let s = self.port(step.va, 2 * max_t * 16)?.cast::<i32>();
        let p = self.port(pos.va, 2 * max_t * heads * 4)?.cast::<i32>();
        let put = |r: u64, cell: u64| unsafe {
            for (k, v) in [cell, cell + 1, (cell + 1) / 4, cell + 1]
                .into_iter()
                .enumerate()
            {
                s.add((r * 4) as usize + k).write_volatile(v as i32);
            }
            for h in 0..heads {
                p.add((r * heads + h) as usize).write_volatile(cell as i32);
            }
        };
        let last = tokens[tokens.len() - 1];
        for r in 0..u64::from(rows) {
            let token = tokens.get(r as usize).copied().unwrap_or(last);
            unsafe { t.add(r as usize).write_volatile(token as i32) };
            put(r, u64::from(position) + r);
        }
        let mut steps = 0usize;
        if kind == 3 {
            let context = self.model().image().description().context;
            let start = u64::from(position) + u64::from(a);
            steps = (d.max_drafts as u64)
                .min(max_t - 1)
                .min(context.saturating_sub(start)) as usize;
            put(2 * max_t - 1, start);
            for j in 1..steps as u64 {
                put(max_t + j - 1, start + j);
            }
            let out = self
                .port(drafts.va, u64::from(d.max_drafts) * 4)?
                .cast::<i32>();
            for j in 0..d.max_drafts as usize {
                unsafe { out.add(j).write_volatile(-1) };
            }
            let r = self.port(row.va, 8)?.cast::<i32>();
            unsafe {
                r.write_volatile(a as i32);
                r.add(1).write_volatile(0);
            }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        Ok(steps)
    }
    /// Answer the round's rendezvous once the window's picks are published:
    /// the accepted rows (a decode window keeps its first token and every
    /// draft its row before predicted; a prompt round keeps its rows), the
    /// commit port for them, and the draft head's ports. Then the verdict
    /// flag lets the commit and the draft head run.
    fn decide(&mut self) -> Result<()> {
        let Some(mut round) = self.round else {
            return Ok(());
        };
        if round.held || round.decided || !round.meet {
            return Ok(());
        }
        let [forward, verdict] = self.flags()?;
        if forward.2.load(core::sync::atomic::Ordering::Acquire) < round.value {
            return Ok(());
        }
        self.judge(&mut round)?;
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        verdict
            .2
            .store(round.value, core::sync::atomic::Ordering::Release);
        self.round = Some(round);
        Ok(())
    }
    /// The verdict itself: the picks, what the window keeps and emits, the
    /// commit port, and the draft head's ports.
    fn judge(&self, round: &mut Round) -> Result<()> {
        let cells = self
            .port(self.output_address, round.rows as u64 * 4)?
            .cast::<i32>();
        let mut picks = [0u32; MAX_PREFILL];
        for (t, pick) in picks.iter_mut().enumerate().take(round.rows) {
            *pick = unsafe { cells.add(t).read_volatile() } as u32;
        }
        let keep = if round.prompt {
            round.rows
        } else {
            let mut a = 0;
            while a + 1 < round.rows && round.tokens[a + 1] == picks[a] {
                a += 1;
            }
            a + 1
        };
        round.picks = picks;
        round.emitted_count = 0;
        if !round.prompt {
            round.emitted[..keep].copy_from_slice(&picks[..keep]);
            round.emitted_count = keep;
        } else if round.last {
            round.emitted[0] = picks[round.rows - 1];
            round.emitted_count = 1;
        }
        let commit = self
            .port(self.model().live().roles.commit.va, 40)?
            .cast::<i32>();
        unsafe {
            commit.write_volatile(keep as i32);
            commit.add(1).write_volatile(keep as i32 - 1);
            for t in 0..8usize {
                let at = if t < keep {
                    (round.position as usize + t) as i32
                } else {
                    -1
                };
                commit.add(2 + t).write_volatile(at);
            }
        }
        if let Some((kind, _)) = round.head {
            // A draft-prompt row's token is the prompt's next one, or the
            // window's first output after the prompt's last row; a draft's
            // row t token is the window's pick for it.
            let mut next = [0u32; MAX_PREFILL];
            let request = self.requests[round.request].as_ref().ok_or(Error::State)?;
            let n = if kind == 2 {
                for (t, slot) in next.iter_mut().enumerate().take(round.rows) {
                    let at = round.position as usize + t + 1;
                    *slot = if at < request.count {
                        request.prompt[at]
                    } else {
                        picks[round.rows - 1]
                    };
                }
                round.rows
            } else {
                next[..round.rows].copy_from_slice(&picks[..round.rows]);
                round.rows
            };
            self.stage_head(
                kind,
                round.span as u32,
                round.position,
                keep as u32 - 1,
                &next[..n],
            )?;
        }
        round.decided = true;
        Ok(())
    }
    /// The template with the fewest rows that holds `rows`, among the kinds
    /// that run one Request's own rows: a `window` first, then the `prefill`
    /// a wider round needs. The kinds are ordered, so a prompt longer than
    /// the widest window is still served when the Image carries a prefill;
    /// one with no such template keeps the window's `Capacity`.
    fn template_for(&self, rows: u32) -> Result<u32> {
        let graphs = &self.model().image().graphs;
        for kind in [
            modelos_core::image::TEMPLATE_WINDOW,
            modelos_core::image::TEMPLATE_PREFILL,
        ] {
            let mut best: Option<(u32, u32)> = None;
            for index in 0..graphs.count() {
                let template = graphs.get(index).map_err(|_| Error::Invalid)?;
                if template.kind() == kind
                    && template.rows() >= rows
                    && best.is_none_or(|(_, fewest)| template.rows() < fewest)
                {
                    best = Some((index, template.rows()));
                }
            }
            if let Some((index, _)) = best {
                return Ok(index);
            }
        }
        Err(Error::Capacity)
    }
    /// One row of every live Request, each in a state slot of its own at
    /// its frontier. A Request that has not run takes a free slot and names
    /// it in `reset`, so its state is put back before the round (the
    /// original's per-slot reset); one that ran keeps the slot it has.
    ///
    /// This is what makes several Requests share one Program (design piece
    /// B): the row count is the live Requests', not one window's, and the
    /// slots are the Image's own (`Live::slots`), so a Request holds its
    /// state across rounds without the owner naming a slot.
    fn slot_rows(
        &self,
        banks: &mut [Option<(usize, u32, u32)>; MAX_SLOTS],
        reset: &mut [usize; MAX_SLOTS],
        resets: &mut usize,
    ) -> Result<()> {
        let mut taken = [false; MAX_SLOTS];
        for request in self.requests.iter().flatten() {
            if let Some(k) = request.bank {
                taken[k] = true;
            }
        }
        for r in 0..self.requests.len() {
            let Some(request) = self.requests[r].as_ref() else {
                continue;
            };
            let bank = match request.bank {
                Some(k) => k,
                None => {
                    let k = (0..MAX_SLOTS).find(|&k| !taken[k]).ok_or(Error::Capacity)?;
                    taken[k] = true;
                    reset[*resets] = k;
                    *resets += 1;
                    k
                }
            };
            let limit = (request.count + request.budget as usize).min(request.prompt.len() - 1);
            if (request.frontier as usize) < limit {
                let at = request.frontier;
                banks[bank] = Some((r, at, request.prompt[at as usize]));
            }
        }
        Ok(())
    }
    /// A bound slot's round: the captured `window` template for the round's
    /// rows, compiled through the one recorder and prepared on this slot's
    /// device under the key its one node names.
    fn prepare_template(
        &mut self,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        if batch.is_empty() || batch.len() > MAX_REQUESTS {
            return Err(Error::Invalid);
        }
        if self.program.is_some() || self.round.is_some() || self.native.is_some() {
            note(
                b"ROLE_GRAPH_BUSY serial=",
                &[
                    (b"", serial),
                    (b" program=", u64::from(self.program.is_some())),
                    (b" round=", u64::from(self.round.is_some())),
                    (
                        b" round_pos=",
                        self.round.as_ref().map_or(0, |r| u64::from(r.position)),
                    ),
                ],
            );
            return Err(Error::State);
        }
        let _ = self.prepared.take();
        let first = batch[0];
        let refuse = |site: u64, code: u64| {
            note(
                b"ROLE_GRAPH_ROUND prepare_error site=",
                &[
                    (b"", site),
                    (b" code=", code),
                    (b" position=", u64::from(first.position)),
                    (b" works=", batch.len() as u64),
                ],
            );
        };
        let mut round = Round {
            request: self.slot(first)?,
            held: false,
            tokens: [0; MAX_PREFILL],
            rows: 0,
            position: 0,
            prompt: false,
            last: false,
            head: None,
            span: 0,
            meet: false,
            value: 0,
            decided: false,
            emitted: [0; MAX_PREFILL],
            emitted_count: 0,
            picks: [0; MAX_PREFILL],
            slots: false,
            banks: [None; MAX_SLOTS],
            packets: (0, 0),
            final_run: true,
            lookup: false,
            lookup_match: 0,
            started: now_ns(),
        };
        // Every token this round answers is known already: it runs nothing.
        let mut answered = true;
        for work in batch {
            let request = self.requests[self.slot(*work)?]
                .as_ref()
                .ok_or(Error::State)?;
            // A prompt round needs its rows committed; a decode round needs
            // the token after its position.
            let needed = if (work.position as usize) < request.count {
                work.position + work.count
            } else {
                work.position + 1
            };
            if request.frontier < needed {
                answered = false;
            }
        }
        if answered {
            let Some(_) = self.cpu.as_ref() else {
                return Err(Error::State);
            };
            round.held = true;
            self.round = Some(round);
            self.serial = serial;
            self.passes = 0;
            *nodes.first_mut().ok_or(Error::Capacity)? = Node {
                device: 1,
                op: Op::Cpu {
                    kernel: super::walk::HELD,
                    args: 0,
                    rows: modelos_core::resources::Rows { first: 0, count: 1 },
                    producer: modelos_core::resources::Producer::NONE,
                    release: modelos_core::resources::Release::NONE,
                },
                after: &[],
            };
            return Ok(1);
        }
        // Held answers use Request history only. The captured device row
        // table below still has its original, smaller state-slot bound.
        if batch.len() > MAX_SLOTS {
            return Err(Error::Invalid);
        }
        self.native_untracked()?;
        // One live Request runs single-sequence windows on state slot 0;
        // several live Requests run the slot window, each in its own state
        // slot. Taking slot 0 for one Request while others are live resets or
        // moves their state (the repeated streams since `8523b214`); this is
        // the rule of `4ca8f338`, the build whose streams read as text.
        let live = self.requests.iter().flatten().count();
        // The `batch` hook planned the round: one Request's window or
        // prefill on state slot 0, or the slot window. A planned window
        // still never takes slot 0 while another Request is live there.
        let lone = self.planned != modelos_core::engine::policy::StepRound::Slots
            && live == 1
            && batch.len() == 1;
        let context = self.model().image().description().context;
        let max_drafts = self.model().live().draft.max_drafts as usize;
        let mut moved = None;
        let mut reset = [0usize; MAX_SLOTS];
        let mut resets = 0usize;
        let index;
        if lone {
            // One Request: single-sequence windows on state slot 0, eight
            // prompt rows a round and decode in draft-head windows.
            let r = round.request;
            let request = self.requests[r].as_ref().ok_or(Error::State)?;
            match request.bank {
                None => {
                    reset[0] = 0;
                    resets = 1;
                }
                Some(0) => {}
                Some(k) => moved = Some((k, 0)),
            }
            let start = request.frontier;
            round.position = start;
            round.prompt = (start as usize) < request.count;
            if round.prompt {
                // The round runs `count` rows from the frontier. The
                // engine's Work position is the prompt's length every
                // round, so the position does not say where this round
                // starts.
                let end = (start + first.count) as usize;
                let rows = end.saturating_sub(start as usize);
                if rows == 0 || rows > MAX_PREFILL || end > request.count {
                    return Err(Error::Invalid);
                }
                round.tokens[..rows].copy_from_slice(&request.prompt[start as usize..end]);
                round.rows = rows;
                round.last = end == request.count;
                // Which publication run this round replays. A template
                // whose packets fit one submission is one run; a wider one is
                // walked in contiguous runs, and only the run that reaches
                // the last publication advances the Request.
                round.packets = (0, 0);
                round.final_run = true;
            } else if request.draft_count == max_drafts
                && request.drafts_at == start
                && u64::from(start) + 2 * MAX_WINDOW as u64 <= context
            {
                round.tokens[0] = request.prompt[start as usize];
                round.tokens[1..=max_drafts].copy_from_slice(&request.drafts[..max_drafts]);
                round.rows = 1 + max_drafts;
            } else {
                round.tokens[0] = request.prompt[start as usize];
                round.rows = 1;
            }
            // Prompt lookup (Strata's serve default, `--suffix-draft 3`):
            // the draft policy, between Steps, wrote this window's drafts
            // where the text repeats an earlier stretch and the lookup pays
            // (`policy::draft_round`); the window carries them instead of
            // the MTP's.
            if let Some(l) = self
                .lookup
                .take()
                .filter(|l| l.request == r && l.at == start)
            {
                if !round.prompt
                    && u64::from(start) + 2 * MAX_WINDOW as u64 <= context
                    && l.count + 1 <= MAX_WINDOW
                {
                    round.tokens[1..=l.count].copy_from_slice(&l.tokens[..l.count]);
                    round.rows = 1 + l.count;
                    round.lookup = true;
                    round.lookup_match = l.matched;
                }
            }
            index = self
                .template_for(round.rows as u32)
                .inspect_err(|e| refuse(1, *e as u64))?;
            let span = self
                .model()
                .image()
                .graphs
                .get(index)
                .map_err(|_| Error::Invalid)?
                .rows();
            round.span = u64::from(span);
            round.head = if round.prompt {
                self.template_of(2, span).map(|i| (2, i))
            } else if u64::from(start) + 2 * MAX_WINDOW as u64 <= context {
                self.template_of(3, span).map(|i| (3, i))
            } else {
                None
            };
        } else {
            // Several Requests: a slot window, one row of every live Request
            // in its own state slot, each at its frontier. A Request starts
            // in a free slot, put back to its initial state.
            round.slots = true;
            self.slot_rows(&mut round.banks, &mut reset, &mut resets)?;
            // The slot window: one row of each Request in its own state slot,
            // so the template holds at least `MAX_SLOTS` rows. Named by kind,
            // not by the capture's index, as every other selection is.
            index = self
                .slots_template()
                .ok_or(Error::Capacity)
                .inspect_err(|e| refuse(1, *e as u64))?;
            round.span = u64::from(
                self.model()
                    .image()
                    .graphs
                    .get(index)
                    .map_err(|_| Error::Invalid)?
                    .rows(),
            );
            round.rows = MAX_SLOTS;
        }
        // A move between slots, and the slots Requests start in.
        let mut copies = [(0u64, 0u64, 0u64); MAX_COPIES];
        let copied = self
            .round_copies(moved, &reset[..resets], &mut copies)
            .inspect_err(|e| refuse(8, *e as u64))?;
        let uploading = !self.uploaded.get();
        if uploading {
            for (_, _, word) in self.flags().inspect_err(|e| refuse(9, *e as u64))? {
                word.store(0, core::sync::atomic::Ordering::Release);
            }
        }
        let mut rows = None;
        // The slots each Request now holds.
        if round.slots {
            for (k, bank) in round.banks.iter().enumerate() {
                if let Some((r, _, _)) = bank {
                    if let Some(request) = self.requests[*r].as_mut() {
                        request.bank = Some(k);
                    }
                }
            }
            self.stage_slots(&round.banks, round.span)
                .inspect_err(|e| refuse(7, *e as u64))?;
        } else {
            if let Some(request) = self.requests[round.request].as_mut() {
                request.bank = Some(0);
            }
            let prefilling = self
                .model()
                .image()
                .graphs
                .get(index)
                .map(|t| t.kind() == modelos_core::image::TEMPLATE_PREFILL)
                .unwrap_or(false);
            rows = self
                .stage_inputs(
                    round.request,
                    round.position,
                    &round.tokens[..round.rows],
                    round.span,
                    prefilling,
                )
                .inspect_err(|e| refuse(7, *e as u64))?;
        }
        let registry = self
            .registry
            .ok_or(Error::State)
            .inspect_err(|e| refuse(2, *e as u64))?;
        let mut storage = self
            .storage
            .take()
            .ok_or(Error::State)
            .inspect_err(|e| refuse(3, *e as u64))?;
        // From here the storage is out of the field and `compile_template`
        // consumes it, so a refusal would leave the slot with none: it would
        // answer `State` at this same check (site 3) for the rest of its life,
        // not for one round. Every non-`Copy` member is a borrowed slice, so
        // the parts below are enough to hand it back.
        let keep = Keep::snapshot(&mut storage);
        // A prefill template's own packet set is replayed in submission-sized
        // runs: one `Submission` takes fewer than 2^21 words, and the
        // 505-row template's 6,804 publications are 2,746,487. Each
        // publication copies one row and then runs its own launches, so a run
        // is a slice of publications and the round walks them in order. The
        // segment names the key, so consecutive runs are distinct Programs.
        let key = Key {
            program: u64::from(index) + 1,
            segment: 0,
            bindings: self.activation_id,
        };
        // The rendezvous: a single-sequence window publishes its picks before
        // its commit, and the commit and the draft head wait for the owner's
        // verdict. A slot window's commit is known before it runs.
        round.value = (serial & 0x3fff_ffff) as u32;
        let [(fm, fo, fw), (vm, vo, vw)] = match self.flags() {
            Ok(flags) => flags,
            Err(error) => {
                refuse(9, error as u64);
                self.storage = Some(unsafe { keep.restore() });
                return Err(error);
            }
        };
        let forward = unsafe {
            modelos_core::gpu::program::CoherentFlag::after_prepare(
                match modelos_core::memory::state::transfer::MappedRange::new(fm, fo, 4) {
                    Ok(range) => range,
                    Err(_) => {
                        refuse(10, Error::Invalid as u64);
                        self.storage = Some(keep.restore());
                        return Err(Error::Invalid);
                    }
                },
                fw,
                round.value,
            )
        };
        let forward = match forward {
            Ok(flag) => flag,
            Err(error) => {
                refuse(10, error as u64);
                self.storage = Some(unsafe { keep.restore() });
                return Err(Error::Invalid);
            }
        };
        let verdict = unsafe {
            modelos_core::gpu::program::CoherentFlag::after_prepare(
                match modelos_core::memory::state::transfer::MappedRange::new(vm, vo, 4) {
                    Ok(range) => range,
                    Err(_) => {
                        refuse(11, Error::Invalid as u64);
                        self.storage = Some(keep.restore());
                        return Err(Error::Invalid);
                    }
                },
                vw,
                round.value,
            )
        };
        let verdict = match verdict {
            Ok(flag) => flag,
            Err(error) => {
                refuse(11, error as u64);
                self.storage = Some(unsafe { keep.restore() });
                return Err(Error::Invalid);
            }
        };
        let split = if round.slots {
            None
        } else {
            // A rendezvous where something runs after the picks: the
            // window's commit, or the draft head after a window that commits
            // itself.
            let (commit, launches) = match self.commit_launch(index) {
                Ok(value) => value,
                Err(error) => {
                    refuse(12, error as u64);
                    self.storage = Some(unsafe { keep.restore() });
                    return Err(error);
                }
            };
            commit.or(round.head.map(|_| launches + 1))
        };
        round.meet = split.is_some();
        let model = self.model();
        // A prefill forward whose packets do not fit one submission replays
        // them in runs: the largest prefix from the cursor that stays under
        // the submission's word bound. A run that does not reach the last
        // publication leaves the Request's frontier where it was, so the
        // engine asks for the same rows again and the next run continues.
        if round.prompt {
            let template = model
                .image()
                .graphs
                .get(index)
                .map_err(|_| Error::Invalid)?;
            let per_run = packet_run(&template, PACKET_BUDGET).map_err(|_| Error::Capacity)?;
            let from = match self.requests[round.request].as_mut() {
                Some(request) => {
                    if request.packet_cursor >= template.pushes() || rows.is_none() {
                        request.packet_cursor = 0;
                    }
                    core::mem::take(&mut request.packet_cursor)
                }
                None => return Err(Error::State),
            };
            let count = per_run.min(template.pushes().saturating_sub(from));
            round.packets = (from, count);
            round.final_run = from + count >= template.pushes();
            // Raise the word every replayed packet's trailing wait reads to
            // the run's highest publication count. The capture's driver wrote
            // each publication's count before submitting it; here the run's
            // rows are all staged before it posts, so one write for the run
            // satisfies every packet's `>=` condition.
            if let Some(rows) = rows {
                // The word is what each packet's trailing wait compares
                // *against*: `0x200426c0, hi, lo, count, 4` waits for
                // `>= count`, and `row_wait` rewrites only the address. A
                // packet whose count the run's rows satisfy is what makes
                // the chain advance, so the run publishes the largest count
                // its own packets name — one publication alone included,
                // where a zero would leave the word at 0 and a `>= 1` wait
                // spinning forever (job
                // bench-flash-sharegpt-1client-1795196710624088053: one
                // publication, `rel=0x13f00000001`, never fenced).
                // The programs's copies are what moves the signal, and their
                // last value is `copied + 1` (`value()` starts at 2). The
                // capture's own counts come from a longer driver stream and
                // are unreachable here; `row_wait` writes this same figure
                // into every packet's comparison, so both sides agree.
                let value = (copied as u32).saturating_add(1);
                if value != 0 {
                    unsafe { *self.port(rows.wait_at, 4)?.cast::<u32>() = value };
                    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
                }
            }
        }
        let run_delta = crate::flash::program::capture_delta(self.model());
        let program = match model.compile_template(
            index,
            registry,
            storage,
            key,
            batch,
            self.mappings,
            &copies[..copied],
            split.map(|s| (s, &forward, &verdict)),
            round.head.map(|(_, i)| i),
            rows,
            if round.prompt {
                Some(round.packets)
            } else {
                None
            },
            run_delta,
        ) {
            Ok(program) => program,
            Err(error) => {
                // The compile consumed the storage; the snapshot hands the
                // same borrows back, so the next round is not refused for it.
                let shape = model
                    .image()
                    .graphs
                    .get(index)
                    .map(|t| (t.qmds(), t.pushes()))
                    .unwrap_or((0, 0));
                note(
                    b"ROLE_GRAPH_ROUND compile_refused",
                    &[
                        (b" template=", u64::from(index)),
                        (b" qmds=", u64::from(shape.0)),
                        (b" pushes=", u64::from(shape.1)),
                        (b" rows=", round.rows as u64),
                        (
                            b" descriptors=",
                            u64::try_from(keep.descriptor_len).unwrap_or(0),
                        ),
                        (b" push_words=", u64::try_from(keep.push_len).unwrap_or(0)),
                        (b" from=", u64::from(round.packets.0)),
                        (b" count=", u64::from(round.packets.1)),
                    ],
                );
                // The two numbers a push-bound refusal is about are the
                // round's packet words (printed just above by
                // `ROLE_GRAPH_PACKETS`) and the arena it wrote into (the
                // `push_words` in this same line); the recorder keeps no
                // state across modules for them.
                refuse(4, error as u64);
                self.storage = Some(unsafe { keep.restore() });
                return Err(Error::Invalid);
            }
        };
        let recording = program.recording();
        // The program is adopted before the submission borrows it, so a
        // refusal below hands both it and the storage back.
        self.program = Some(program);
        let submission = match unsafe {
            self.program
                .as_ref()
                .unwrap()
                .owner_submission(self.mappings)
        } {
            Ok(submission) => submission,
            Err(error) => {
                refuse(5, error as u64);
                self.storage = self.program.take().map(Compiled::into_storage);
                return Err(Error::Invalid);
            }
        };
        // The captured window's CPU walk is a declared peer of this exact
        // Program: the device publishes `seq`, the worker publishes `flag`,
        // and both words live in retained operand mappings. Build that
        // dependency from the Submission before moving it into the device so
        // the Program validates its mappings, pushbuffer exclusion and row
        // scope instead of reconstructing raw Producer/Release values later.
        let worker =
            (|| -> Result<Option<(usize, modelos_core::model::experts::ReadyDependency)>> {
                if nodes.is_empty() {
                    return Err(Error::Capacity);
                }
                if self.cpu.is_none() {
                    return Ok(None);
                }
                let live = self.model().live();
                let template = self
                    .model()
                    .image()
                    .graphs
                    .get(index)
                    .map_err(|_| Error::Invalid)?;
                let steps = (0..template.waits())
                    .filter(|&w| template.wait(w).is_ok_and(|w| w.flag == live.roles.flag.va))
                    .count();
                if steps > 0xffff || (steps != 0 && nodes.len() < 2) {
                    return Err(Error::Capacity);
                }
                Ok(if steps == 0 {
                    None
                } else {
                    let rows = if round.slots {
                        MAX_SLOTS as u32
                    } else {
                        round.rows as u32
                    };
                    let mapped_flag = |va: u64| -> Result<_> {
                        let range = self
                            .mappings
                            .iter()
                            .find_map(|mapping| {
                                let offset = va.checked_sub(mapping.virtual_address())?;
                                modelos_core::memory::state::transfer::MappedRange::new(
                                    mapping, offset, 4,
                                )
                                .ok()
                            })
                            .ok_or(Error::Invalid)?;
                        // The flag's CPU alias is this same RAM Object, never
                        // the initial-content staging copy of a VRAM bank.
                        let cpu = unsafe {
                            &*ram_view(self.mappings, va, 4)?
                                .cast::<core::sync::atomic::AtomicU32>()
                        };
                        Ok((range, cpu))
                    };
                    let (producer_range, producer_cpu) = mapped_flag(live.roles.seq.va)?;
                    let (release_range, release_cpu) = mapped_flag(live.roles.flag.va)?;
                    let producer = unsafe {
                        modelos_core::gpu::program::CoherentFlag::after_prepare(
                            producer_range,
                            producer_cpu,
                            1,
                        )
                    }
                    .map_err(|_| Error::Invalid)?;
                    let release = unsafe {
                        modelos_core::gpu::program::CoherentFlag::after_prepare(
                            release_range,
                            release_cpu,
                            steps as u32,
                        )
                    }
                    .map_err(|_| Error::Invalid)?;
                    let dependency = unsafe {
                        submission.worker_dependency(
                            Some(&producer),
                            Some(&release),
                            modelos_core::resources::Rows {
                                first: 0,
                                count: rows,
                            },
                        )
                    }
                    .map_err(|_| Error::Invalid)?;
                    Some((steps, dependency))
                })
            })();
        let worker = match worker {
            Ok(worker) => worker,
            Err(error) => {
                self.storage = self.program.take().map(Compiled::into_storage);
                return Err(error);
            }
        };
        let prepared = match self.device.as_mut() {
            Some(device) => device.prepare(submission),
            None => Err(Error::State),
        };
        if let Err(error) = prepared {
            refuse(6, error as u64);
            self.storage = self.program.take().map(Compiled::into_storage);
            return Err(error);
        }
        if uploading {
            self.uploaded.set(true);
        }
        if let Some((_, to)) = moved {
            if let Some(request) = self.requests[round.request].as_mut() {
                request.bank = Some(to);
            }
        }
        note(
            b"ROLE_GRAPH_ROUND prepared template=",
            &[
                (b"", u64::from(index)),
                (b" t=", now_ns()),
                (b" rows=", round.rows as u64),
                (b" kernels=", recording.kernels as u64),
                (b" words=", recording.words as u64),
                (b" serial=", serial),
                (b" copies=", copied as u64),
                (b" head=", round.head.map_or(0, |(_, i)| u64::from(i) + 1)),
                (b" split=", u64::from(split.unwrap_or(0))),
                (b" works=", batch.len() as u64),
            ],
        );
        self.round = Some(round);
        self.serial = serial;
        self.passes = 0;
        *nodes.first_mut().ok_or(Error::Capacity)? = Node {
            device: 0,
            op: Op::Gpu {
                program: key.program,
                segment: key.segment,
                bindings: key.bindings,
            },
            after: &[],
        };
        // One CPU walk per window step, concurrent with the GPU Program and in
        // step order: it waits for the doorbell (`seq` reaches k + 1) and its
        // release raises `flag` to k + 1, which the step's wait kernel reads.
        // It runs the window's real rows (a slot window's, every slot's).
        let Some((steps, dependency)) = worker else {
            return Ok(1);
        };
        if let Some(filler) = self.filler {
            filler.open_round(!round.slots && !round.prompt, !round.prompt);
        }
        self.walk_round = self.walk_round.wrapping_add(1) & 0xffff_ffff;
        let round = u64::from(self.walk_round) << 16;
        // The round's walk is one Op: it waits for each step's doorbell and
        // raises `flag` itself (`walk::ROUND`); its own producer is the first
        // doorbell and its release the last step's `flag`.
        nodes[1] = Node {
            device: 1,
            op: Op::Cpu {
                kernel: super::walk::ROUND,
                args: round | steps as u64,
                rows: dependency.rows,
                producer: dependency.producer,
                release: dependency.release,
            },
            after: &[],
        };
        let walks = 1;
        // One Op a helper, for the whole round: it computes the missed
        // Experts the walk puts on the board, from the first step to the
        // last, on its own AP.
        let helpers = self.cpu.as_ref().map_or(0, CpuRings::helpers);
        if helpers == 0 || 1 + walks + helpers > nodes.len() {
            return Ok(1 + walks);
        }
        for j in 0..helpers {
            nodes[1 + walks + j] = Node {
                device: 1,
                op: Op::Cpu {
                    kernel: super::walk::ASSIST,
                    args: (j as u64) << 48 | round | steps as u64,
                    rows: modelos_core::resources::Rows { first: 0, count: 1 },
                    producer: modelos_core::resources::Producer::NONE,
                    release: modelos_core::resources::Release::NONE,
                },
                after: &[],
            };
        }
        Ok(1 + walks + helpers)
    }
    #[cfg(test)]
    pub(crate) fn device_less(activation_id: u64, model: &'a Model<'a>) -> Self {
        Self {
            activation_id,
            composition: None,
            native_execution: None,
            join_writer: modelos_core::engine::policy::join_split,
            state_banks: [None; MAX_REQUESTS],
            resident: None,
            model: Some(model),
            output: None,
            output_address: model.live().roles.out.va,
            device: None,
            requests: [const { None }; MAX_REQUESTS],
            longest_prompt: MAX_PROMPT,
            request_capacity: MAX_REQUESTS,
            prepared: None,
            stages: [Stage {
                layer: 0,
                program: 0,
                kind: super::Layer::Gdn,
            }; MAX_STAGES],
            walks: [Expert::EMPTY; MAX_LAYERS],
            serial: 0,
            registry: None,
            storage: None,
            mappings: &[],
            pool_mappings: None,
            program: None,
            mtp_programs: [None, None],
            mtp_storage: [None, None],
            passes: 0,
            uploaded: core::cell::Cell::new(false),
            round: None,
            native: None,
            draft_outcome: None,
            lookup: None,
            planned: modelos_core::engine::policy::StepRound::Window,
            alone_windows: 0,
            conversation: None,
            restore_needed: None,
            restore_step: None,
            cpu: None,
            walk_round: 0,
            filler: None,
        }
    }
    /// The round this slot builds itself, exactly as the queued one would
    /// arrive: the planner's stages for this geometry and a walk per Expert
    /// stage.
    ///
    /// The walks are the one part that needs owner-issued state: each is the
    /// ModelGpu-listed kernel and its arguments, which resolve at runtime.
    /// Until that resolution exists, the walks here are the zero walk, and
    /// `prepare` reports the CPU Ops they name.
    fn build(&mut self, phase: super::forward::Phase, batch: &'a [Work]) -> Result<Forward<'a>> {
        let geometry = self
            .model()
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        // The stage and walk buffers sit at fixed addresses inside the slot's
        // charged frame and the slot does not move while it is bound, so the
        // round borrows them for `'a` as the trait's `&mut self` cannot say.
        // One `prepare` at a time is the port's own contract.
        let stages: &'a mut [Stage; MAX_STAGES] =
            unsafe { &mut *core::ptr::addr_of_mut!(self.stages) };
        let walks: &'a [Expert; MAX_LAYERS] = unsafe { &*core::ptr::addr_of!(self.walks) };
        let planned = prompt_step::stages(&geometry, 1, stages).map_err(|_| Error::Invalid)?;
        let stages: &'a [Stage] = &stages[..planned];
        let first = batch.first().ok_or(Error::Invalid)?.position;
        let count = u32::try_from(batch.len()).map_err(|_| Error::Capacity)?;
        let rows = modelos_core::engine::step::Rows { first, count };
        let forward = forward::forward(
            geometry,
            unsafe { &mut *core::ptr::addr_of_mut!(self.stages) },
            &walks[..walk_count(stages)],
            phase,
            rows,
        )
        .map_err(|_| Error::Invalid)?;
        Ok(forward.1)
    }
    /// The OS handle over this slot. Refuses a slot with no activation, which
    /// is the one state `Binding::after_retention` cannot express.
    pub(crate) fn binding(&'a mut self) -> Result<os_model::Binding<'a>> {
        os_model::Binding::after_retention(self)
    }
    fn model(&self) -> &'a Model<'a> {
        *self.model.as_ref().expect("a loaded Flash slot")
    }
    fn slot(&self, work: Work) -> Result<usize> {
        self.requests
            .iter()
            .position(|request| {
                request
                    .as_ref()
                    .is_some_and(|r| r.work.handle == work.handle && r.work.request == work.request)
            })
            .ok_or(Error::Stale)
    }
}

/// The draft table the draft policy reads and writes between Steps
/// (`policy::draft_round`): the next window is a lone Request's decode window
/// with room for a full window before the context's end.
impl modelos_core::engine::policy::DraftTable for FlashSlot<'_> {
    fn take_outcome(&mut self) -> Option<modelos_core::engine::policy::DraftOutcome> {
        self.draft_outcome.take()
    }
    fn next_window(&self) -> Option<(&[u32], &[u32], usize)> {
        let mut live = self.requests.iter().flatten();
        let request = live.next()?;
        if live.next().is_some() {
            return None;
        }
        let start = request.frontier as usize;
        let context = self.model().image().description().context;
        if start < request.count
            || start >= request.prompt.len()
            || start as u64 + 2 * MAX_WINDOW as u64 > context
        {
            return None;
        }
        let max_drafts = self.model().live().draft.max_drafts as usize;
        let mtp: &[u32] = if request.draft_count == max_drafts
            && request.drafts_at == request.frontier
            && max_drafts < MAX_WINDOW
        {
            &request.drafts[..max_drafts]
        } else {
            &[]
        };
        Some((&request.prompt[..=start], mtp, MAX_WINDOW - 1))
    }
    fn set_lookup(&mut self, tokens: &[u32], matched: usize) {
        let Some((index, request)) = self
            .requests
            .iter()
            .enumerate()
            .find_map(|(i, r)| r.as_ref().map(|r| (i, r)))
        else {
            return;
        };
        let count = tokens.len().min(MAX_WINDOW - 1);
        let mut l = Lookup {
            request: index,
            at: request.frontier,
            tokens: [0; MAX_WINDOW],
            count,
            matched,
        };
        l.tokens[..count].copy_from_slice(&tokens[..count]);
        self.lookup = Some(l);
    }
}

impl<'a> Runtime<'a> for FlashSlot<'a> {
    fn activation_id(&self) -> u64 {
        self.activation_id
    }
    /// A graph Image is the only representation this slot serves, and the
    /// model's own facts — every field read from that same Image — are the
    /// identity it must carry.
    fn load(&mut self, image: &Image) -> Result<()> {
        if self.model.is_none() {
            return Err(Error::State);
        }
        self.validate_image(image)?;
        // The admission limits are the Image's: the positions it declares,
        // less the one the next token needs, and the rows its Plan holds.
        // They are read once, here, so `reserve` needs no model.
        let live = self.model().live();
        let context = usize::try_from(self.model().image().description().context)
            .map_err(|_| Error::Invalid)?;
        // Native token storage is charged for the declared context. Captured
        // Images retain their original inline storage limit.
        let longest = context.saturating_sub(1);
        // Captured slot windows retain stage_slots' original bank array.
        // Native Requests use the activation's actually charged bank table.
        let slots = usize::try_from(live.slots.count).map_or(usize::MAX, |n| n);
        let capacity = self
            .native_execution
            .as_ref()
            .map_or(MAX_PROMPT, NativeExecutionFrame::sequence_capacity);
        let banks = self
            .native_execution
            .as_ref()
            .map_or(MAX_SLOTS, |frame| frame.layout().banks as usize);
        if longest > capacity || slots > MAX_REQUESTS || slots > banks {
            return Err(Error::Capacity);
        }
        self.longest_prompt = longest;
        self.request_capacity = slots;
        Ok(())
    }
    fn retain_binding(&mut self, activation_id: u64) {
        self.activation_id = activation_id;
    }
    /// Flash's queue is the owner's own: the graph Image carries no
    /// separate OS/runlist queue of its own to name.
    fn queue_id(&self) -> u32 {
        0
    }
    /// Flash's device is bound at activation, not at construction. Before
    /// that, asking for it is a state error the caller cannot express through
    /// this signature, so the message names what is missing.
    /// The walk's missed Expert blobs, read while it waits.
    fn service(
        &mut self,
        step: &dyn os_model::RoundStep,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        if self.program.is_some() {
            self.decide()?;
        }
        match (self.filler, self.model) {
            (Some(filler), Some(model)) => unsafe { filler.serve(model) },
            _ => Ok(()),
        }?;
        self.service_prompt(step, nodes)
    }
    fn devices_mut(
        &mut self,
    ) -> (
        &mut GpuDevice<'a, 'a>,
        Option<&mut dyn modelos_core::engine::Device>,
    ) {
        self.note_waiting();
        (
            self.device
                .as_mut()
                .expect("a Flash slot's GpuDevice is bound at activation"),
            self.cpu
                .as_mut()
                .map(|c| c as &mut dyn modelos_core::engine::Device),
        )
    }
    fn device_mut(&mut self) -> &mut GpuDevice<'a, 'a> {
        self.note_waiting();
        self.device
            .as_mut()
            .expect("a Flash slot's GpuDevice is bound at activation")
    }
    /// Accept the model's round. It is copied here, by value and by
    /// reference, so the scheduler's staging buffer is not retained.
    unsafe fn queue(&mut self, round: os_model::Round<'_, 'a>) -> Result<()> {
        if self.prepared.is_some() {
            return Err(Error::State);
        }
        let forward = *round.get::<FlashRound>().ok_or(Error::Invalid)?;
        self.prepared = Some(forward);
        Ok(())
    }
    /// Where the state lives is the discriminator `Identity` does not carry: a
    /// native Image with these same numbers keeps KV pages, this model keeps a
    /// running bank per slot, so both are checked, and the identity is rebuilt
    /// from the Image this model parsed.
    fn validate_image(&self, image: &Image) -> Result<()> {
        if image.publishes_prefix() {
            return Err(Error::Invalid);
        }
        let expected = Image::graph(&self.model().facts(), image.bounds().weights_device)?;
        if expected.identity() != image.identity() {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    fn reserve(&mut self, work: Work, prompt: &[u32], budget: u32) -> Result<()> {
        // The limit was read from the Image at `load`: its context is the
        // positions it declares, one of which the next token needs, which is
        // the same rule `Envelope::declared` applies to a native Image.
        // The bound is the actual retained sequence's storage, whether a
        // native charged slice or the captured/device-less inline fallback.
        let capacity = self
            .native_execution
            .as_ref()
            .map_or(MAX_PROMPT, NativeExecutionFrame::sequence_capacity);
        if prompt.is_empty()
            || prompt.len() > capacity
            || prompt.len() > self.longest_prompt
            || budget == 0
        {
            return Err(Error::Invalid);
        }
        // The Plan declares the rows one round holds, which is the request
        // count its workspace was sized for.
        // `MAX_REQUESTS` is the table's length, as `MAX_PROMPT` is the
        // array's: a field naming more than it holds is still bounded by it.
        if self.requests.iter().flatten().count() >= self.request_capacity.min(MAX_REQUESTS) {
            return Err(Error::Capacity);
        }
        if self
            .requests
            .iter()
            .flatten()
            .any(|r| r.work.handle == work.handle && r.work.request == work.request)
        {
            return Err(Error::Invalid);
        }
        // Strata's conversation cache: a prompt that starts with the
        // checkpoint's tokens and goes on resumes in its slot at its length.
        let live = self.conversation_resume(prompt);
        let resumed = live.map(|(_, position, _)| position);
        if let Some(len) = resumed {
            note(
                b"ROLE_GRAPH_CHECKPOINT resumed len=",
                &[(b"", len as u64), (b" prompt=", prompt.len() as u64)],
            );
        }
        let index = self
            .requests
            .iter()
            .position(Option::is_none)
            .ok_or(Error::Capacity)?;
        // The entry is vacant; every other retained Request owns a disjoint
        // sequence. Release drops that borrow before this entry is reused.
        let mut copy = match self.native_execution.as_ref() {
            Some(frame) => match unsafe { frame.request_sequence(index) }? {
                Some(tokens) => RequestTokens::Charged(tokens),
                None => RequestTokens::Inline([0; MAX_PROMPT]),
            },
            None => RequestTokens::Inline([0; MAX_PROMPT]),
        };
        copy.fill(0);
        copy[..prompt.len()].copy_from_slice(prompt);
        self.requests[index] = Some(Request {
            work,
            prompt: copy,
            count: prompt.len(),
            budget,
            frontier: resumed.unwrap_or(0) as u32,
            bank: live.map(|(bank, _, _)| bank as usize),
            drafts: [0; MAX_WINDOW],
            draft_count: 0,
            drafts_at: 0,
            packet_cursor: 0,
            checkpoints: CheckpointBoundaries::new(
                prompt,
                resumed.unwrap_or(0),
                resumed.is_none(),
                CheckpointBoundaries::TURN_TOKEN,
            ),
        });
        if let Some(key) = live.and_then(|(_, _, key)| key) {
            self.restore_needed = Some(key);
        }
        Ok(())
    }
    /// A Request that resumed retained state starts at its length; the
    /// engine's Steps then begin where its state stands.
    fn resumed(&self, work: Work) -> u32 {
        self.slot(work)
            .ok()
            .and_then(|index| self.requests[index].as_ref())
            .map_or(0, |request| request.frontier)
    }
    /// The retained copy, never the scheduler's reusable buffer.
    fn prompt(&self, work: Work) -> Result<&[u32]> {
        let index = self.slot(work)?;
        let request = self.requests[index].as_ref().ok_or(Error::State)?;
        Ok(&request.prompt[..request.count])
    }
    fn consumed(&self, work: Work) -> Result<&[u32]> {
        let request = self.requests[self.slot(work)?]
            .as_ref()
            .ok_or(Error::State)?;
        if let (Some(frame), Some(bank)) = (self.native_execution.as_ref(), request.bank) {
            if let Some(version) = frame.version(bank as u32) {
                let end = usize::try_from(version.position).map_err(|_| Error::Capacity)?;
                if end > request.frontier as usize {
                    return Err(Error::State);
                }
                return request.prompt.get(..end).ok_or(Error::State);
            }
        }
        Ok(&request.prompt[..request.count])
    }
    fn release(&mut self, work: Work) -> Result<()> {
        let index = self.slot(work)?;
        self.retain_conversation(index)?;
        self.requests[index] = None;
        // A slot window runs a row for every live Request below its limit,
        // ahead of the engine's Works, so the round in flight may hold one
        // for a Request the engine has just finished (`graph-native-route-r92`).
        // That row's pick is dropped; its state slot is reset when another
        // Request takes it.
        if let Some(round) = self.round.as_mut() {
            for bank in round.banks.iter_mut() {
                if matches!(bank, Some((r, _, _)) if *r == index) {
                    *bank = None;
                }
            }
        }
        Ok(())
    }
    /// What Flash's rounds hold (`policy::Shape`): one Request's window
    /// round, as wide as its widest window template inside the Live port's
    /// own token count; a bound prompt graph or prefill template, offered
    /// inside its charged arena (`Policy::any_prefill`); and the slot window, a row of each
    /// of `MAX_SLOTS` Requests in its own state slot, as at `4ca8f338`. The
    /// the ready-batch policy picks among them for each Step.
    fn shape(&self) -> modelos_core::engine::policy::Shape {
        let window = self.widest_window().unwrap_or(1);
        modelos_core::engine::policy::Shape {
            window,
            each: window,
            prefill: if modelos_core::engine::Policy::any_prefill() {
                self.largest_window().unwrap_or(0).max(self.composed_rows())
            } else {
                0
            },
            slots: self
                .native_execution
                .as_ref()
                .map_or(MAX_SLOTS as u32, |f| f.layout().banks),
        }
    }
    /// The round the `batch` hook planned for the next Step.
    fn plan_round(&mut self, round: modelos_core::engine::policy::StepRound) {
        self.planned = round;
    }
    fn set_placement(&mut self, table: modelos_core::engine::policy::Placement) {
        if let Some(filler) = self.filler {
            filler.set_placement(table);
            // The Instance writes a table between Steps on the owner core,
            // where a smaller keep share gives its surplus back.
            if let Some(model) = self.model {
                unsafe { filler.hold_keep_share(model) };
            }
        }
    }
    fn join_policy(&self) -> Option<modelos_core::model::join::Bank<'_>> {
        self.composition.as_ref()?.join_bank().ok()
    }
    fn access_view(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<Option<modelos_core::memory::access::StateView<'_>>> {
        let Some(model) = self.model else {
            return Ok(None);
        };
        let Some(raw) = model.state_opt()? else {
            return Ok(None);
        };
        for (slot, bank) in self.state_banks.iter().enumerate() {
            let Some(bank) = bank else {
                continue;
            };
            if bank.selected() != slot as u32 {
                return Err(Error::State);
            }
            let schema = model.slot_schema(slot as u32)?;
            let mut canonical = (schema.ranges() == 0).then_some(address);
            for index in 0..schema.ranges() {
                let range = schema.range(index).map_err(|_| Error::Invalid)?;
                if address < range.selected
                    || address - range.selected >= range.bytes
                    || bytes > range.bytes - (address - range.selected)
                {
                    continue;
                }
                canonical = Some(range.canonical + (address - range.selected));
                break;
            }
            let Some(canonical) = canonical else {
                continue;
            };
            let Some((index, region)) = super::state::access_region_index(raw, canonical, bytes)?
            else {
                continue;
            };
            return Ok(Some(modelos_core::memory::access::StateView {
                range: bank
                    .range(region.address, region.bytes)
                    .map_err(|_| Error::Invalid)?,
                bank: slot as u32,
                role: region.role,
                layer: region.layer,
                counter: self.composition.as_ref().and_then(|composition| {
                    let count = super::state::access_region_count(raw).ok()?;
                    composition
                        .state_counts()
                        .row(slot.checked_mul(count)?.checked_add(index)?)
                }),
            }));
        }
        Ok(None)
    }
    fn state_counts(&self) -> Option<modelos_core::memory::access::StateCounters<'_>> {
        self.composition.as_ref().map(Composition::state_counts)
    }
    fn join_source(&self, layer: u32, key: u32) -> Result<modelos_core::model::join::Eligibility> {
        let model = self.model();
        if layer >= model.experts().layers() || key >= model.experts().experts() {
            return Err(Error::Invalid);
        }
        let resident = match self.resident.as_ref() {
            Some(cache) => cache.slot(layer, key)?.is_some(),
            None => false,
        };
        let probe = self.filler.is_some_and(|filler| {
            filler.prompt_gpu_source(layer, key, self.mappings)
                || self
                    .pool_mappings
                    .is_some_and(|maps| filler.prompt_gpu_source(layer, key, maps.get()))
        });
        Ok(modelos_core::model::join::Eligibility { resident, probe })
    }
    fn placement_counters(&self) -> Option<modelos_core::engine::policy::Counters> {
        let filler = self.filler?;
        let (pool_ns, pool_jobs) = filler.pool_counters();
        Some(modelos_core::engine::policy::Counters {
            alone_windows: self.alone_windows,
            decode_windows: filler.decode_windows(),
            pool_ns,
            pool_jobs,
            blob_bytes: filler.blob_bytes(),
            pcie_image: filler.pcie_image(),
        })
    }
    fn draft_table(&mut self) -> Option<&mut dyn modelos_core::engine::policy::DraftTable> {
        Some(self as &mut dyn modelos_core::engine::policy::DraftTable)
    }
    fn swap_table(&self) -> Option<&dyn modelos_core::engine::policy::SwapTable> {
        self.filler
            .map(|filler| filler as &dyn modelos_core::engine::policy::SwapTable)
    }
    fn normalize(&self, batch: &mut [Work], quantum: u32) -> Result<()> {
        if quantum == 0 {
            return Err(Error::Invalid);
        }
        // Positions run to the Image's context, not the window's rows.
        let limit = u32::try_from(self.model().image().description().context).unwrap_or(u32::MAX);
        // A prompt round takes up to the largest window's rows: the 6- and
        // 8-row templates commit their kept rows themselves (the commit
        // port), and the 1-row template advances its state inside its own
        // graph. A decode round is one token, as Qwen's `round_rows`: the
        // engine hands the prompt's length as the Work's count every round.
        // The `batch` hook planned this Step's round (`plan_round`); the
        // bound is that round's widest template.
        let mut row_capacity = PREFILL_ROWS;
        let window = match self.planned {
            modelos_core::engine::policy::StepRound::Prefill => {
                let graph = if batch.len() == 1 {
                    let mut candidate = batch[0];
                    candidate.count = 1;
                    if self.composed_prefix(&[candidate])? {
                        self.composed_rows()
                    } else {
                        0
                    }
                } else {
                    0
                };
                if graph != 0 {
                    row_capacity = graph;
                }
                self.largest_window()?.max(graph)
            }
            modelos_core::engine::policy::StepRound::Window
            | modelos_core::engine::policy::StepRound::Slots => self.widest_window()?,
        };
        let rows = |work: &Work| -> Result<u32> {
            if work.count == 0 || work.position >= limit {
                return Err(Error::Invalid);
            }
            let request = self.requests[self.slot(*work)?]
                .as_ref()
                .ok_or(Error::State)?;
            let prompt = u32::try_from(request.count).map_err(|_| Error::Invalid)?;
            // What is left to run is the Request's own frontier, not the
            // Work's position: the engine hands the same position every
            // round (the prompt's length), while the frontier is how far the
            // template rounds have got. Reading the position made a 158-token
            // prompt run one row a round after its first eight.
            let left = prompt.saturating_sub(request.frontier);
            if self.model().native_state().is_some()
                && self.planned == modelos_core::engine::policy::StepRound::Slots
            {
                return Ok(1);
            }
            Ok(if left > 0 {
                // `quantum` is the engine's per-round token budget (the
                // Image's own prefill width); a round is also no wider than
                // the widest window it runs on.
                quantum
                    .min(window)
                    .min(left)
                    .min(limit.saturating_sub(request.frontier))
                    .min(row_capacity)
            } else {
                1
            })
        };
        let mut total = 0u32;
        for work in batch.iter() {
            total = total.checked_add(rows(work)?).ok_or(Error::Capacity)?;
        }
        if total > window {
            return Err(Error::Capacity);
        }
        for work in batch.iter_mut() {
            work.count = rows(work)?;
        }
        if batch.len() == 1 {
            let mut candidate = batch[0];
            let request = self.requests[self.slot(candidate)?]
                .as_ref()
                .ok_or(Error::State)?;
            let known = (request.count as u32)
                .saturating_sub(request.frontier)
                .saturating_sub(1);
            candidate.count = candidate.count.min(known);
            if self.composed_prefix(&[candidate])? {
                batch[0] = candidate;
            }
        }
        for work in batch.iter_mut() {
            let r = self.requests[self.slot(*work)?]
                .as_ref()
                .ok_or(Error::State)?;
            if (r.frontier as usize) < r.count {
                let end = r.frontier as usize + work.count as usize;
                work.count =
                    (r.checkpoints.limit(r.frontier as usize, end) - r.frontier as usize) as u32;
            }
        }
        Ok(())
    }
    /// Flash's Expert walks run on worker cores after their layer's device
    /// program, so a round may carry both. Until the runtime binds a device
    /// there is no joint Step to say so, and this answers `false`.
    fn mixed(&self) -> bool {
        false
    }
    /// Publish the model's own round: one node per Op `Forward::build` emits,
    /// in its order, each waiting on the node before it.
    ///
    /// The round is a chain: stage `n+1` reads what stage `n` wrote, and an
    /// Expert stage's own producer flag already names the recurrence before
    /// it. The predecessor slices live in a table the same length as the
    /// owner's node bound, because a node borrows its predecessors and the
    /// Step copies nodes by value.
    fn prepare(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        // Both producers use the same owner and Program/Step machinery.
        // Activation-bound native storage carries single-sequence windows;
        // older bindings keep their supported captured templates.
        if self.registry.is_some() {
            if self.restore_needed.is_some() {
                return self.prepare_conversation_restore(phase, batch, serial, nodes);
            }
            if self.composed_prefix(batch)? {
                return self.prepare_prompt(batch, serial, nodes);
            }
            if let Some(plan) = self.native_window_plan(batch)? {
                return self.prepare_native_plan(plan, batch, serial, nodes);
            }
            if let Some(plan) = self.native_batch_plan(batch)? {
                return self.prepare_native_batch(plan, batch, serial, nodes);
            }
            return self.prepare_template(batch, serial, nodes);
        }
        let forward = match self.prepared.take() {
            Some(forward) => forward,
            None => self.build(crate::flash::forward::Phase::from(phase), batch)?,
        };
        if batch.is_empty() {
            return Err(Error::Invalid);
        }
        self.serial = serial;
        let mut index = 0usize;
        let mut error = None;
        let emitted = forward.build(|op| {
            if index >= nodes.len() || index >= PREDECESSORS.len() {
                error = Some(Error::Capacity);
                return Err(Error::Capacity);
            }
            // A graph round's Ops are a Gpu program or a Cpu walk, and
            // neither borrows: the model's own words are copied into them.
            let (device, op) = match op {
                Op::Cpu {
                    kernel,
                    args,
                    rows,
                    producer,
                    release,
                } => (
                    1,
                    Op::Cpu {
                        kernel,
                        args,
                        rows,
                        producer,
                        release,
                    },
                ),
                Op::Gpu {
                    program,
                    segment,
                    bindings,
                } => (
                    0,
                    Op::Gpu {
                        program,
                        segment,
                        bindings,
                    },
                ),
                _ => {
                    error = Some(Error::Invalid);
                    return Err(Error::Invalid);
                }
            };
            let after: &'static [u16] = if index == 0 {
                &[]
            } else {
                &PREDECESSORS[index]
            };
            nodes[index] = Node { device, op, after };
            index += 1;
            Ok(())
        });
        match (emitted, error) {
            (Ok(count), None) => Ok(count),
            (_, Some(error)) => Err(error),
            (Err(_), None) => Err(Error::Invalid),
        }
    }
    fn round_open(&self) -> bool {
        self.native.is_some() || self.restore_step.is_some()
    }
    fn continue_round(
        &mut self,
        serial: u64,
        _completed: usize,
        nodes: &mut [Node<'static>],
    ) -> Result<os_model::RoundStage> {
        if self.restore_step.is_some() {
            self.continue_conversation_restore(serial, nodes)
        } else if self.native.is_some() {
            self.continue_prompt(serial, nodes)
        } else {
            Ok(os_model::RoundStage::COMPLETE)
        }
    }
    /// Drain the round, and when the caller publishes, read the tokens the
    /// graph left in the `out` role's cells.
    ///
    /// The cells are the OS's own retained coherent Object; `Readback`
    /// validates each against the vocabulary before the value is handed out,
    /// so a graph that wrote a token outside the Image's vocabulary is an
    /// error rather than a plausible number.
    fn retire(&mut self, proof: RetiredStep<'_>, out: &mut [u32]) -> Result<()> {
        if self.restore_step.is_some() {
            return self.retire_conversation_restore(proof, out);
        } else if self.native.is_some() {
            return self.retire_prompt(proof, out);
        }
        let batch = match &proof {
            Ok(done) => done.batch(),
            Err(drained) => drained.batch(),
        };
        // The drained round's Program gives its staging back for the next.
        if self.program.is_some() {
            if let Some(device) = self.device.as_mut() {
                device.clear_prepared()?;
            }
            self.storage = self.program.take().map(Compiled::into_storage);
            // A Round that missed more than the tier holds means RAM the
            // tier could use went free since it sized itself: another
            // Instance parked, or one's activation released. Take it now,
            // between Rounds, so the next one hits where this one read.
            if let Some(filler) = self.filler {
                unsafe { filler.grow() };
                // Strata's adaptive tier between rounds: every round lands
                // its swaps, and a decode round counts toward the next
                // choice, which the placement policy makes between Steps.
                filler.land_swaps(self.round.as_ref().is_some_and(|r| !r.prompt));
            }
            // Where the round's Experts came from: `held` is misses the RAM
            // tier answered without a read, `reads` is the ones that reached
            // the disk, and `slots` the RAM tier's own slot count. Printed
            // here rather than only at 1M passes, so a run shorter than ten
            // minutes says which tier served it.
            let held = self.filler.map_or((0, 0, 0), |f| {
                let s = f.state();
                (s.held, s.reads, u64::from(s.slots))
            });
            note(
                b"ROLE_GRAPH_ROUND fenced serial=",
                &[
                    (b"", self.serial),
                    (b" t=", now_ns()),
                    (b" held=", held.0),
                    (b" reads=", held.1),
                    (b" tier=", held.2),
                ],
            );
        }
        if out.len() != batch.len() {
            return Err(Error::Invalid);
        }
        if proof.is_err() {
            return Ok(());
        }
        // A bound slot's round extends its Requests' sequences: a window's
        // kept tokens, a slot window's one token a slot. Every Work is then
        // answered from its Request's sequence: the token after its rows.
        if self.registry.is_some() {
            let mut round = self.round.take().ok_or(Error::State)?;
            let vocab = self.model().image().description().vocab;
            if !round.held && round.slots {
                // A slot round reads its picks from `out`, as a window round
                // does. `tok` holds the staged *inputs* (`stage_slots`
                // writes one token a row), so reading it there answers the
                // prompt's own token: measured, the streams stayed zeros with
                // `tok` and with `out` alike (jobs …1795221084276412329,
                // …1795220708441453879).
                let cells = self
                    .port(self.output_address, MAX_SLOTS as u64 * 4)?
                    .cast::<i32>();
                for (k, bank) in round.banks.iter().enumerate() {
                    let pick = unsafe { cells.add(k).read_volatile() };
                    if let Some((r, at, _)) = bank {
                        if pick < 0 || pick as u64 >= u64::from(vocab) {
                            return Err(Error::Invalid);
                        }
                        let request = self.requests[*r].as_mut().ok_or(Error::State)?;
                        let next = *at as usize + 1;
                        if next >= request.count && next < request.prompt.len() {
                            request.prompt[next] = pick as u32;
                        }
                        request.frontier = at + 1;
                        request.draft_count = 0;
                    }
                }
            } else if !round.held {
                if !round.decided {
                    if round.meet {
                        note(
                            b"ROLE_GRAPH_MEET serial=",
                            &[
                                (b"", self.serial),
                                (b" rows=", round.rows as u64),
                                (b" prompt=", u64::from(round.prompt)),
                                (b" held=", u64::from(round.held)),
                            ],
                        );
                        return Err(Error::State);
                    }
                    self.judge(&mut round)?;
                }
                let rows = round.rows as u64;
                let cells = self.port(self.output_address, rows * 4)?.cast::<i32>();
                let live = &self.model().live().roles;
                let blocks = live.nf.bytes / 4 / (live.tok.bytes / 4).max(1);
                let nf = self.port(live.nf.va, live.nf.bytes)?.cast::<u32>();
                let mut nonfinite = 0u64;
                let mut picks = 0u64;
                let mut picks_hi = 0u64;
                let mut moved = 0u64;
                for t in 0..rows.min(8) {
                    let pick = round.picks[t as usize];
                    if unsafe { cells.add(t as usize).read_volatile() } as u32 != pick {
                        moved |= 1 << t;
                    }
                    if t < 4 {
                        picks |= u64::from(pick & 0xffff) << (16 * t);
                    } else {
                        picks_hi |= u64::from(pick & 0xffff) << (16 * (t - 4));
                    }
                }
                for t in 0..rows.min(64) {
                    if (0..blocks)
                        .any(|b| unsafe { nf.add((t * blocks + b) as usize).read_volatile() } != 0)
                    {
                        nonfinite |= 1 << t;
                    }
                }
                let token = if round.emitted_count > 0 {
                    u64::from(round.emitted[0])
                } else {
                    0
                };
                note(
                    b"ROLE_GRAPH_ROUND token=",
                    &[
                        (b"", token),
                        (b" rows=", rows),
                        (b" serial=", self.serial),
                        (b" picks=", picks),
                        (b" picks_hi=", picks_hi),
                        (b" nonfinite=", nonfinite),
                        (b" accepted=", round.emitted_count as u64),
                        (b" moved=", moved),
                    ],
                );
                if let Some(filler) = self.filler {
                    let f = filler.state();
                    note(
                        b"ROLE_GRAPH_ROUND checks bad_x=",
                        &[
                            (b"", u64::from(f.bad_x)),
                            (b" bad_y=", u64::from(f.bad_y)),
                            (b" reads=", f.reads),
                            (b" refused=", u64::from(f.refused)),
                            (b" plan_us=", f.spent_plan / 1000),
                            (b" fill_us=", f.spent_fill / 1000),
                            (b" compute_us=", f.spent_compute / 1000),
                            (b" gpu_us=", f.spent_gpu / 1000),
                            (b" first_us=", f.spent_first / 1000),
                            (b" gpu_share=", filler.gpu_shared()),
                            (b" tail_skipped=", filler.tail_skipped()),
                            (b" swapped=", filler.swapped()),
                        ],
                    );
                }
                // The drafts the head wrote for the window after this one.
                let mut drafts = [0u32; MAX_WINDOW];
                let mut draft_count = 0usize;
                if let Some((3, _)) = round.head {
                    let d = self.model().live().draft;
                    let at = self
                        .port(d.ports[4].va, u64::from(d.max_drafts) * 4)?
                        .cast::<i32>();
                    for (j, slot) in drafts.iter_mut().enumerate().take(d.max_drafts as usize) {
                        let v = unsafe { at.add(j).read_volatile() };
                        if v < 0 || v as u64 >= u64::from(vocab) {
                            break;
                        }
                        *slot = v as u32;
                        draft_count = j + 1;
                    }
                }
                for &t in &round.emitted[..round.emitted_count] {
                    if u64::from(t) >= u64::from(vocab) {
                        return Err(Error::Invalid);
                    }
                }
                let request = match self.requests[round.request].as_mut() {
                    Some(request) => request,
                    None => {
                        note(
                            b"ROLE_GRAPH_MISSING_REQUEST serial=",
                            &[(b"", self.serial), (b" slot=", round.request as u64)],
                        );
                        return Err(Error::State);
                    }
                };
                // A prefill forward's earlier runs leave the frontier and the
                // cursor where they are, so the engine asks again and the
                // next run continues; the run that replays the last
                // publication is the one that answers.
                if round.prompt && !round.final_run {
                    let (from, count) = round.packets;
                    request.packet_cursor = from + count;
                    request.drafts = drafts;
                    request.draft_count = draft_count;
                    if round.position + round.rows as u32 <= request.frontier.max(round.position) {
                        // Nothing to answer yet; the frontier stands.
                    }
                    return Ok(());
                }
                if round.prompt {
                    request.packet_cursor = 0;
                    if round.last && request.count < request.prompt.len() {
                        request.prompt[request.count] = round.emitted[0];
                    }
                    request.frontier = round.position + round.rows as u32;
                } else {
                    for (t, &token) in round.emitted[..round.emitted_count].iter().enumerate() {
                        let at = round.position as usize + 1 + t;
                        if at < request.prompt.len() {
                            request.prompt[at] = token;
                        }
                    }
                    request.frontier = round.position + round.emitted_count as u32;
                    if !round.slots && round.emitted_count > 0 {
                        let ms = now_ns().saturating_sub(round.started) as f64 / 1e6;
                        self.draft_outcome = Some(modelos_core::engine::policy::DraftOutcome {
                            lookup: round.lookup,
                            rows: round.rows,
                            accepted: round.emitted_count - 1,
                            matched: round.lookup_match,
                            ms,
                        });
                        // A one-Request window: the placement policy reads
                        // the CPU pool's rate over these (`PcieAuto`).
                        self.alone_windows += 1;
                    }
                }
                request.drafts = drafts;
                request.draft_count = draft_count;
                request.drafts_at = request.frontier;
            }
            for (j, work) in batch.iter().enumerate() {
                let request = self.requests[self.slot(*work)?]
                    .as_ref()
                    .ok_or(Error::State)?;
                // A prompt row answers the token after its own rows; a
                // decode row answers the one token it produced, which sits at
                // the Work's own position — the engine's next Step asks for
                // `position + 1`, one past what exists (`frontier=0x8a
                // at=0x8b position=0x8a count=1 req_count=0x7d`, job
                // bench-flash-qwen-strata-1795207713348508363 round 0x93).
                // The frontier is where the answer is: a slot round sets
                // it per bank, a decode row leaves it at the token it just
                // produced, and the engine's Work position may name a row
                // the model already answered (`frontier=0x84 at=0x85
                // position=0x85`, job
                // bench-flash-qwen-strata-1795208544359043426 round 0x4f).
                // The frontier is where the answer is, for a prompt row
                // and a decode row alike: the model sets it from the rows it
                // just ran (`frontier=0x7d at=0x7e position=0x7c count=2`,
                // job bench-flash-qwen-strata-1795208865723952374 round
                // 0x117), and the Work's own count is the engine's request,
                // not what the round consumed.
                // Measured 2026-11-21T07:10Z: the receipt's `position + 1`
                // here gives uniq 6/1/0 where `request.frontier` gives
                // 4/2/5 — worse, not better (jobs `…1795244982402507691` vs
                // `…1795244497913631680`). So `0432ad41` was not the text
                // defect and this stays as it was.
                let at = if (work.position as usize) < request.count {
                    work.position + work.count
                } else {
                    work.position + 1
                };
                if self.serial < 4 || (self.serial % 512 == 0) {
                    note(
                        b"ROLE_GRAPH_DECODE serial=",
                        &[
                            (b"", self.serial),
                            (b" frontier=", u64::from(request.frontier)),
                            (b" at=", u64::from(at)),
                            (b" position=", u64::from(work.position)),
                            (b" count=", u64::from(work.count)),
                            (
                                b" prompt_at=",
                                u64::from(request.prompt.get(at as usize).copied().unwrap_or(0)),
                            ),
                            (
                                b" prompt_at_m1=",
                                u64::from(
                                    request
                                        .prompt
                                        .get((at as usize).wrapping_sub(1))
                                        .copied()
                                        .unwrap_or(0),
                                ),
                            ),
                        ],
                    );
                }
                if request.frontier < at || at as usize >= request.prompt.len() {
                    note(
                        b"ROLE_GRAPH_ANSWER serial=",
                        &[
                            (b"", self.serial),
                            (b" frontier=", u64::from(request.frontier)),
                            (b" at=", u64::from(at)),
                            (b" position=", u64::from(work.position)),
                            (b" count=", u64::from(work.count)),
                            (b" req_count=", request.count as u64),
                        ],
                    );
                    return Err(Error::State);
                }
                let token = request.prompt[at as usize];
                if u64::from(token) >= u64::from(vocab) {
                    return Err(Error::Invalid);
                }
                out[j] = token;
            }
            return Ok(());
        }
        let readback = match self.output.as_ref() {
            Some(readback) => readback,
            None => {
                note(b"ROLE_GRAPH_NO_OUTPUT serial=", &[(b"", self.serial)]);
                return Err(Error::State);
            }
        };
        let vocab = self.model().image().description().vocab;
        readback.validate(self.output_address, out.len(), vocab)?;
        readback.read_validated(self.output_address, out);
        Ok(())
    }
    /// The common prefix-store hook is empty for running-bank Images.
    /// Conversation state restores through this runtime's own Step prefix.
    unsafe fn restore(
        &self,
        _work: Work,
        _version: &Version,
        _done: &os_model::program::CompletedStep<'_>,
    ) -> Result<()> {
        Err(Error::State)
    }
    fn version(&self, work: Work) -> Result<Version> {
        let index = self.slot(work)?;
        let request = self.requests[index].as_ref().ok_or(Error::State)?;
        if self
            .restore_needed
            .is_some_and(|key| request.bank == Some(key.bank as usize))
        {
            return Ok(Version::default());
        }
        if let (Some(frame), Some(bank)) = (self.native_execution.as_ref(), request.bank) {
            if let Some(version) = frame.version(bank as u32) {
                return Ok(version);
            }
        }
        Ok(Version {
            position: u64::from(request.work.position),
            ..Version::default()
        })
    }
    fn info(&self) -> Option<ProgramInfo> {
        None
    }
    fn descriptors(&self) -> Option<&[u8]> {
        None
    }
    /// Park: the drained slot hands its channel back to the Image's owner.
    fn detach(&mut self) -> Result<Channel<'a>> {
        if self.program.is_some()
            || self.prepared.is_some()
            || self.requests.iter().any(Option::is_some)
        {
            return Err(Error::State);
        }
        self.conversation = None;
        let device = self.device.take().ok_or(Error::State)?;
        match device.into_channel() {
            Ok(channel) => Ok(channel),
            Err(device) => {
                self.device = Some(device);
                Err(Error::State)
            }
        }
    }
    fn is_idle(&self) -> bool {
        self.prepared.is_none()
            && self.program.is_none()
            && self.native.is_none()
            && self.restore_step.is_none()
    }
}

#[cfg(test)]
#[path = "runtime_tests.rs"]
pub(crate) mod tests;
