// SPDX-License-Identifier: MIT
//! Flash's implementation of the OS runtime port, in caller-retained storage.
//!
//! Activation binds the actual recorder, mappings, device and worker rings.
//! Request retention and publication use that one binding throughout drainage.
use super::program::{Program as Compiled, Registry};
use super::Model;
use modelos_core::{
    gpu::{
        channel::Channel,
        execution::{GpuDevice, Key},
        page_tables::Mapping,
        program::Storage,
    },
    memory::{Region, Version},
    model::{self as os_model, program::CompletedStep, CheckpointLayout, Runtime, StateCopy},
    step::{Node, Op},
    Error, Image, Phase, Result, Work,
};

mod composition;
mod history;
mod native_execution;
mod native_frame;
mod native_inputs;
mod native_mtp;
mod native_window;
mod prompt;
pub(crate) use prompt::PromptBody;
mod resident;
pub use composition::{
    Composition, CompositionFrame, CompositionLayout, DeviceBuffer, DraftBatch, DraftRound,
    HostBuffer, PromptInputs,
};
pub use native_execution::{NativeExecutionArguments, NativeExecutionFrame, NativeExecutionLayout};
pub(crate) use native_frame::{NativeLayerFrame, NativeLayerLayout};
pub(crate) use native_inputs::{
    NativeInputFrame, NativeInputLayout,
};
pub use native_mtp::NativeMtpLayout;
pub(crate) use native_mtp::{NativeMtpFrame, NativeMtpInput};
pub use native_window::NativeWindowLayout;
pub(crate) use native_window::{NativeCommitInputs, NativeWindowFrame, Stage};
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
pub(crate) const PACKET_FRAME: usize = 7 + 22 + 8;
/// Command headroom used by the captured Image's staging estimate.
pub(crate) const PACKET_TAIL: usize = (MAX_COPIES + 2) * 23 + 13 + 4096;
pub(crate) const PACKET_BUDGET: usize =
    modelos_core::gpu::channel::PUSH_WORD_LIMIT as usize - 1
        - (PACKET_TAIL + PACKET_FRAME + 4096);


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
/// Flash's model-owned runtime, retained in the charged argument frame.
pub(crate) struct FlashSlot<'a> {
    composition: Option<&'a Composition<'a>>,
    native_execution: Option<&'a NativeExecutionFrame<'a>>,
    state_banks: [Option<&'a modelos_core::image::BankBinding<'a>>; MAX_REQUESTS],
    resident: Option<ResidentSources<'a, 'a>>,
    /// The context's own parsed model, borrowed: one parse of the Image
    /// serves both the activation port and this runtime.
    model: Option<&'a Model<'a>>,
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
    serial: u64,
    /// The one recorder's inputs, bound at activation: the activation's
    /// registry, its command and descriptor staging, and every mapping it
    /// retains, the banks at their alias VAs among them. A bound slot's round
    /// is the captured template for its rows, compiled from these.
    registry: Registry<'a>,
    storage: Option<Storage<'a>>,
    mappings: &'a [&'a Mapping],
    pool_mappings: Option<&'a core::cell::Cell<&'a [&'a Mapping]>>,
    /// The round's compiled Program, held until its Step drains.
    program: Option<Compiled<'a, 'a>>,
    /// Body, Commit and the two MTP passes retain charged command storage.
    /// A bank change replaces that pass after all earlier readers drained.
    retained_programs: [Option<Compiled<'a, 'a>>; 5],
    retained_shapes: [Option<prompt::ProgramShape>; 5],
    retained_storage: [Option<Storage<'a>>; 5],
    /// The CPU rings the activation gave this slot, device 1 of the round's
    /// Step: the walk's, where each round's per-layer walks run
    /// (`flash::walk`), and the helpers', which compute the CPU share with
    /// it (`walk::ASSIST`).
    cpu: Option<CpuRings<'a>>,
    /// The COPY channel this Instance takes at its first round and holds
    /// until detach: the pool's lease and the Step device that runs the
    /// declared Moves over its channel (device 2).
    copy: Option<modelos_core::gpu::program::WorkerCopy<'a, 'a>>,
    copy_lease: Option<modelos_core::gpu::copy::Lease<'a>>,
    workers: Option<&'a crate::activation::FlashContext<'a>>,
    /// Rounds with walks this slot has prepared: each round's walk and
    /// helper Ops name it.
    walk_round: u32,
    /// The context's reader of missed Expert blobs, served once a pass.
    filler: Option<&'a super::walk::Filler>,
    /// Whether a round has run since the activation: the first keeps the
    /// captured slot tables (`round_copies`) and clears the round flags.
    uploaded: core::cell::Cell<bool>,
    native: Option<prompt::PromptRound<'a>>,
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
}

/// A Flash slot's CPU device: the walk's ring (0) and one ring a helper. A
/// walk Op goes to the walk's ring; a helper's Op (`walk::ASSIST`, its index
/// in `args` bits 48 up) to that helper's ring. Every ring has one slot, so a
/// helper's round Op holds its AP until the round's last step.
pub(crate) struct CpuRings<'a> {
    rings: [Option<modelos_core::engine::CpuDevice<'a, 1>>; 1 + super::walk::MAX_HELPERS],
    poll: usize,
    filler: &'a super::walk::Filler,
    model: &'a Model<'a>,
}
impl<'a> CpuRings<'a> {
    pub(crate) fn new(
        walk: modelos_core::engine::CpuDevice<'a, 1>,
        helpers: [Option<modelos_core::engine::CpuDevice<'a, 1>>; super::walk::MAX_HELPERS],
        filler: &'a super::walk::Filler,
        model: &'a Model<'a>,
    ) -> Self {
        let mut rings = [const { None }; 1 + super::walk::MAX_HELPERS];
        rings[0] = Some(walk);
        for (target, helper) in rings[1..].iter_mut().zip(helpers) {
            *target = helper;
        }
        Self { rings, poll: 0, filler, model }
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
        // The Step owner polls this device, including retained Program rounds.
        // Keep the original disk reader on that core, before collecting AP Ops.
        unsafe { self.filler.serve(self.model) };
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

/// The CPU view of `bytes` at the Image VA `va`: a RAM bank the activation
/// mapped there in place (one of `mappings`), through its Object's direct-map
/// alias.
pub(super) fn ram_view(mappings: &[&Mapping], va: u64, bytes: u64) -> Result<*mut u8> {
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
    Ok(unsafe { base.add(offset as usize) })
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
    for (control, tensors) in [(false, &image.tensors), (true, image.controls())] {
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b).ok()?;
            if bank.tier != 1 {
                continue;
            }
            for a in 0..bank.aliases {
                let alias = tensors.alias(bank.alias + a).ok()?;
                if va >= alias.va && bytes <= bank.bytes && va - alias.va <= bank.bytes - bytes {
                    let staged = modelos_core::image::staging(image, mappings, control, b)?;
                    return Some(
                        staged.virtual_address() + modelos_core::image::BANK_ALIGN + (va - alias.va),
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

pub(super) use modelos_core::platform::envelope::now_ns;

// One rare-event line to the serial log at once: the OS's one `note`, with its
// one formatter and buffer (`modelos_core::log::fields`, `NOTE_LINE`). A
// round's preparation, its refusal and its fence are rare events, not
// per-token output.
pub(crate) use modelos_core::log::note;
#[cfg(test)]
use modelos_core::log::{fields as note_line, NOTE_LINE};

/// Storage for one Instance's request slots. The admitted count is the Live
/// port's own `slots.count`; this is the array's length, and `load` refuses
/// a Live port whose slot count it cannot hold.
pub(crate) const MAX_REQUESTS: usize = 8;

impl<'a> FlashSlot<'a> {
    /// A slot for the model an admitted context parsed. No device is bound
    /// and nothing is published; `load` is the first thing that can refuse.
    pub(crate) fn new(
        model: &'a Model<'a>,
        device: GpuDevice<'a, 'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        cpu: Option<CpuRings<'a>>,
        workers: &'a crate::activation::FlashContext<'a>,
        filler: Option<&'a super::walk::Filler>,
            composition: &'a Composition<'a>,
        native_execution: &'a NativeExecutionFrame<'a>,
        resident: ResidentSources<'a, 'a>,
        pool_mappings: &'a core::cell::Cell<&'a [&'a Mapping]>,
        state_banks: [Option<&'a modelos_core::image::BankBinding<'a>>; MAX_REQUESTS],
    ) -> Self {
        Self {
            composition: Some(composition),
            native_execution: Some(native_execution),
            state_banks,
            resident: Some(resident),
            model: Some(model),
            device: Some(device),
            requests: [const { None }; MAX_REQUESTS],
            longest_prompt: MAX_PROMPT,
            request_capacity: MAX_REQUESTS,
            serial: 0,
            registry,
            storage: Some(storage),
            mappings,
            pool_mappings: Some(pool_mappings),
            program: None,
            retained_programs: [const { None }; 5],
            retained_shapes: [None; 5],
            retained_storage: [const { None }; 5],
            uploaded: core::cell::Cell::new(false),
            native: None,
            draft_outcome: None,
            lookup: None,
            planned: modelos_core::engine::policy::StepRound::Window,
            alone_windows: 0,
            cpu,
            copy: None,
            copy_lease: None,
            workers: Some(workers),
            // Rounds go on from the walk's last one: its helpers stop at a
            // round's last step by that count, which a park does not reset.
            walk_round: filler.map_or(0, |f| f.last_round()),
            filler,
        }
    }
    fn state_bank(&self, slot: usize) -> Option<&'a modelos_core::image::BankBinding<'a>> {
        self.state_banks.get(slot).copied().flatten()
    }
    fn single_request(&self, batch: &[Work]) -> bool {
        batch.len() == 1 && self.requests.iter().flatten().count() == 1
    }
    /// The available native window or captured window/prefill capacity.
    /// Composed prompt chunks are offered separately by composed_rows.
    /// A slot with no model keeps the storage's bound.
    fn window_rows(&self, prefill: bool) -> Result<u32> {
        let Some(model) = self.model else {
            return Ok(MAX_REQUESTS as u32);
        };
        let graphs = &model.image().graphs;
        // A window's rows are staged into the Live port's own token array, so
        // a window wider than that array cannot run. A prefill template fills
        // its own token buffer and is not bound by it.
        let port = u32::try_from(model.live().roles.tok.bytes / 4).unwrap_or(0);
        let mut rows = self
            .native_execution
            .map_or(0, |f| f.layout().window.capacity);
        for index in 0..graphs.count() {
            let template = graphs.get(index).map_err(|_| Error::Invalid)?;
            let window = template.kind() == modelos_core::image::TEMPLATE_WINDOW;
            let wide = prefill && template.kind() == modelos_core::image::TEMPLATE_PREFILL;
            if (window && template.rows() <= port) || wide {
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
                self.model().visit_state_ranges(0, |canonical, _, bytes| {
                    let lo = (base + span.offset).max(canonical);
                    let hi = (base + span.offset + span.bytes).min(canonical + bytes);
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
                    let ((_, source, bytes), (_, destination, _)) = (
                        a.range(index).map_err(|_| Error::Invalid)?,
                        b.range(index).map_err(|_| Error::Invalid)?,
                    );
                    push(Some(source), destination, bytes)?;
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
                let ((_, source, bytes), (_, destination, _)) = (
                    a.range(r).map_err(|_| Error::Invalid)?,
                    b.range(r).map_err(|_| Error::Invalid)?,
                );
                push(Some(source), destination, bytes)?;
            }
        }
        // A range in VRAM (its alias maps VRAM, which no CPU view reaches) is
        // copied back from its staging; a range in RAM is reset in place, a
        // re-activation's among them.
        for &k in reset {
            model.visit_state_ranges(k as u32, |canonical, selected, bytes| {
                if ram_view(self.mappings, selected, bytes).is_err()
                    && staging_address(model, self.mappings, selected, bytes).is_some()
                {
                    push(
                        staging_address(model, self.mappings, selected, bytes),
                        selected,
                        bytes,
                    )?;
                } else {
                    self.reset_in_place(selected, canonical, bytes)?;
                }
                Ok(())
            })?;
        }
        Ok(n)
    }
    /// Keep the captured tables inside slot 0's ranges, before any round
    /// writes them, for the ranges a Request's start resets in place.
    fn keep_tables(&self) -> Result<()> {
        {
            use modelos_core::memory::MemoryRegion;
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
                unsafe { MemoryRegion::allocate(2, total.max(1).next_multiple_of(4096), 4096) }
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
    pub(crate) fn binding(&'a mut self) -> os_model::Binding<'a> {
        os_model::Binding::after_retention(self)
    }
    fn model(&self) -> &'a Model<'a> {
        *self.model.as_ref().expect("a loaded Flash slot")
    }
    /// A token published into this Request by a successfully drained window.
    fn answer(&self, work: Work) -> Result<Option<u32>> {
        let request = self.request(work)?;
        let rows = if (work.position as usize) < request.count {
            work.count
        } else {
            1
        };
        let at = work.position + rows;
        if request.frontier < at {
            return Ok(None);
        }
        Ok(Some(request.prompt[at as usize]))
    }
    fn request(&self, work: Work) -> Result<&Request<'a>> {
        self.requests[self.slot(work)?].as_ref().ok_or(Error::Invalid)
    }
    fn slot(&self, work: Work) -> Result<usize> {
        self.requests
            .iter()
            .position(|request| {
                request
                    .as_ref()
                    .is_some_and(|r| r.work.handle == work.handle && r.work.request == work.request)
            })
            .ok_or(Error::Invalid)
    }
}

/// The draft table the draft policy reads and writes between Steps
/// (the policy object's draft hook): the next window is a lone Request's decode window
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
    /// A graph Image is the only representation this slot serves, and the
    /// model's own facts — every field read from that same Image — are the
    /// identity it must carry.
    fn load(&mut self, image: &Image) -> Result<()> {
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
            .map_or(MAX_PROMPT, NativeExecutionFrame::sequence_capacity);
        let banks = self
            .native_execution
            .map_or(MAX_REQUESTS, |frame| frame.layout().banks as usize);
        if longest > capacity || slots > MAX_REQUESTS || slots > banks {
            return Err(Error::Capacity);
        }
        self.longest_prompt = longest;
        self.request_capacity = slots;
        Ok(())
    }
    /// Flash's queue is the owner's own: the graph Image carries no
    /// separate OS/runlist queue of its own to name.
    fn queue_id(&self) -> u32 {
        0
    }
    fn devices_mut(
        &mut self,
    ) -> (
        &mut GpuDevice<'a, 'a>,
        Option<&mut dyn modelos_core::engine::Device>,
        Option<&mut dyn modelos_core::engine::Device>,
    ) {
        (
            self.device
                .as_mut()
                .expect("a Flash slot's GpuDevice is bound at activation"),
            self.cpu
                .as_mut()
                .map(|c| c as &mut dyn modelos_core::engine::Device),
            self.copy
                .as_mut()
                .map(|c| c as &mut dyn modelos_core::engine::Device),
        )
    }
    fn device_mut(&mut self) -> &mut GpuDevice<'a, 'a> {
        self.device
            .as_mut()
            .expect("a Flash slot's GpuDevice is bound at activation")
    }
    fn reserve(&mut self, work: Work, prompt: &[u32], budget: u32) -> Result<()> {
        // The limit was read from the Image at `load`: its context is the
        // positions it declares, one of which the next token needs, which is
        // the same rule `Envelope::declared` applies to a native Image.
        // The bound is the actual retained sequence's storage, whether a
        // native charged slice or the captured/device-less inline fallback.
        let capacity = self
            .native_execution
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
        let index = self
            .requests
            .iter()
            .position(Option::is_none)
            .ok_or(Error::Capacity)?;
        // The entry is vacant; every other retained Request owns a disjoint
        // sequence. Release drops that borrow before this entry is reused.
        let mut copy = match self.native_execution {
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
            frontier: 0,
            bank: None,
            drafts: [0; MAX_WINDOW],
            draft_count: 0,
            drafts_at: 0,
        });
        Ok(())
    }
    /// The retained copy, never the scheduler's reusable buffer.
    fn prompt(&self, work: Work) -> Result<&[u32]> {
        let request = self.request(work)?;
        Ok(&request.prompt[..request.count])
    }
    fn committed_output(&self, work: Work) -> Result<Option<u32>> {
        self.answer(work)
    }
    fn consumed(&self, work: Work) -> Result<&[u32]> {
        let request = self.request(work)?;
        if let (Some(frame), Some(bank)) = (self.native_execution, request.bank) {
            if let Some(version) = frame.version(bank as u32) {
                return Ok(&request.prompt[..version.position as usize]);
            }
        }
        Ok(&request.prompt[..request.count])
    }
    fn release(&mut self, work: Work) -> Result<()> {
        let index = self.slot(work)?;
        self.requests[index] = None;
        Ok(())
    }
    /// What Flash's rounds hold (`policy::Shape`): one Request's window
    /// round, as wide as its widest window template inside the Live port's
    /// own token count; a bound prompt graph or prefill template, offered
    /// inside its charged arena (`Policy::any_prefill`); and the slot window, a row of each
    /// of the live Requests in its own state slot, as at `4ca8f338`. The
    /// the ready-batch policy picks among them for each Step.
    fn shape(&self) -> modelos_core::engine::policy::Shape {
        let window = self.window_rows(false).unwrap_or(1);
        modelos_core::engine::policy::Shape {
            window,
            each: window,
            prefill: if modelos_core::engine::Policy::any_prefill() {
                self.window_rows(true).unwrap_or(0).max(self.composed_rows())
            } else {
                0
            },
            slots: self
                .native_execution
                .map_or(MAX_REQUESTS as u32, |f| f.layout().banks),
        }
    }
    /// The round the `batch` hook planned for the next Step.
    fn plan_round(&mut self, round: modelos_core::engine::policy::StepRound) {
        self.planned = round;
    }
    fn set_placement(&mut self, table: modelos_core::engine::policy::abi::Placement) {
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
        self.composition.map(|c| c.join_bank())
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
            let schema = model.slot_schema(slot as u32)?;
            let mut canonical = (schema.ranges() == 0).then_some(address);
            for index in 0..schema.ranges() {
                let (slot_zero, selected, region_bytes) = schema.range(index).map_err(|_| Error::Invalid)?;
                if address < selected
                    || address - selected >= region_bytes
                    || bytes > region_bytes - (address - selected)
                {
                    continue;
                }
                canonical = Some(slot_zero + (address - selected));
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
                counter: self.composition.and_then(|composition| {
                    let count = super::state::access_region_count(raw).ok()?;
                    composition
                        .state_counts()
                        .row(slot * count + index)
                }),
            }));
        }
        Ok(None)
    }
    fn state_counts(&self) -> Option<modelos_core::memory::access::StateCounters<'_>> {
        self.composition.map(Composition::state_counts)
    }
    fn join_source(&self, layer: u32, key: u32) -> Result<modelos_core::model::join::Eligibility> {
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
            blob_bytes: filler.tier.slot_bytes(0),
            pcie_image: filler.pcie_image(),
        })
    }
    fn fill(&self) -> (u64, u64) {
        self.filler.map_or((0, 0), |filler| filler.fill())
    }
    fn draft_table(&mut self) -> Option<&mut dyn modelos_core::engine::policy::DraftTable> {
        Some(self as &mut dyn modelos_core::engine::policy::DraftTable)
    }
    fn swap_table(&self) -> Option<&dyn modelos_core::engine::policy::SwapTable> {
        self.filler
            .map(|filler| filler as &dyn modelos_core::engine::policy::SwapTable)
    }
    fn normalize(&self, batch: &mut [Work], quantum: u32) -> Result<()> {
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
                    if self.composed_for(&[candidate], self.planned, self.single_request(&[candidate]))? {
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
                self.window_rows(true)?.max(graph)
            }
            modelos_core::engine::policy::StepRound::Window
            | modelos_core::engine::policy::StepRound::Slots => self.window_rows(false)?,
        };
        let rows = |work: &Work| -> Result<u32> {
            let request = self.request(*work)?;
            let prompt = request.count as u32;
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
        for work in batch.iter_mut() {
            work.count = rows(work)?;
        }
        if batch.len() == 1 {
            let mut candidate = batch[0];
            let request = self.request(candidate)?;
            let known = (request.count as u32)
                .saturating_sub(request.frontier)
                .saturating_sub(1);
            candidate.count = candidate.count.min(known);
            if self.composed_for(&[candidate], self.planned, self.single_request(&[candidate]))? {
                batch[0] = candidate;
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
    /// Prepare only from the actual activation-bound recorder and device.
    fn prepare(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
        checkout: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<usize> {
        // A refusal names its site and code in the log ring, once.
        let site = |site: u64| {
            move |error: Error| {
                note(b"ROLE_FLASH_PREPARE site=", &[(b"", site), (b" code=", error as u64)]);
                error
            }
        };
        self.hold_copy(checkout).map_err(site(0))?;
        if self.native.is_some()
            || self.composition.is_none()
            || self.resident.is_none()
            || self.cpu.is_none()
            || self.filler.is_none()
            || self.native_execution.is_none()
        {
            return Err(Error::State);
        }
        let single = self.single_request(batch);
        if self.composed_for(batch, self.planned, single).map_err(site(1))? {
            return self.prepare_prompt(batch, serial, nodes).map_err(site(2));
        }
        if let Some(plan) = self.native_window_plan(batch, single).map_err(site(3))? {
            return self.prepare_native_plan(plan, batch, serial, nodes).map_err(site(4));
        }
        if let Some(plan) = self.native_batch_plan(batch, single).map_err(site(5))? {
            return self.prepare_native_batch(plan, batch, serial, nodes).map_err(site(6));
        }
        Err(Error::Capacity)
    }
    fn round_open(&self) -> bool {
        self.native.is_some()
    }
    fn continue_round(
        &mut self,
        serial: u64,
        _completed: usize,
        nodes: &mut [Node<'static>],
        _checkout: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<os_model::RoundStage> {
        if self.native.is_some() {
            self.continue_prompt(nodes)
        } else {
            Ok(os_model::RoundStage::COMPLETE)
        }
    }
    /// Drain the round, and when the caller publishes, read the tokens the
    /// graph left in the `out` role's cells.
    ///
    /// State and emitted tokens publish only after the matching successful drain.
    fn retire(&mut self, proof: CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        self.retire_prompt(proof, out)
    }

    /// Memory's Store copied the running state into the bank `checkpoint`
    /// chose; its positional K/V already held these tokens. The Request
    /// starts there.
    unsafe fn restore(
        &mut self,
        work: Work,
        version: &Version,
        _done: &os_model::program::CompletedStep<'_>,
    ) -> Result<()> {
        let bank = self.snapshot_bank(work, StateCopy::Restore(*version))?;
        let native = self.native_execution.ok_or(Error::State)?;
        modelos_core::memory::state::copy_version(native.version_record(bank)?, version);
        native.release_saved(bank);
        native.published(bank);
        let index = self.slot(work)?;
        let request = self.requests[index].as_mut().ok_or(Error::State)?;
        request.bank = Some(bank as usize);
        request.frontier = version.position as u32;
        Ok(())
    }
    /// A Snapshot holds the bank's running state only (`bank_regions`).
    fn checkpoint_layout(&self, work: Work, copy: StateCopy) -> Result<Option<CheckpointLayout>> {
        let Ok(bank) = self.snapshot_bank(work, copy) else {
            return Ok(None);
        };
        let native = self.native_execution.ok_or(Error::State)?;
        let version = match copy {
            StateCopy::Restore(version) => version,
            _ => native.version(bank).ok_or(Error::State)?,
        };
        let (count, payload_bytes) = self.model().running_space()?;
        Ok(Some(CheckpointLayout {
            version,
            frozen: version,
            schema_bytes: 0,
            space: modelos_core::memory::SchemaWorkspace {
                bytes: u64::from(count) * core::mem::size_of::<Region>() as u64,
                region_capacity: count,
                payload_bytes,
                ..Default::default()
            },
        }))
    }
    fn checkpoint(
        &self,
        work: Work,
        copy: StateCopy,
        _schema: &mut [u8],
        regions: &mut [Region],
    ) -> Result<CheckpointLayout> {
        let layout = self.checkpoint_layout(work, copy)?.ok_or(Error::Capacity)?;
        let bank = self.snapshot_bank(work, copy)?;
        let bank = self.state_bank(bank as usize).ok_or(Error::State)?;
        self.model()
            .bank_regions(layout.version.position, bank, regions)
            .map_err(|_| Error::Invalid)?;
        Ok(layout)
    }
    fn version(&self, work: Work) -> Result<Version> {
        let request = self.request(work)?;
        if let (Some(frame), Some(bank)) = (self.native_execution, request.bank) {
            if let Some(version) = frame.version(bank as u32) {
                return Ok(version);
            }
        }
        Ok(Version {
            position: u64::from(request.work.position),
            ..Version::default()
        })
    }
    /// Park: the drained slot hands its channel back to the Image's owner.
    fn detach(&mut self) -> Result<Channel<'a>> {
        if let Some(copy) = self.copy.take() {
            match copy.into_parts() {
                Ok((taken, _)) => unsafe {
                    self.copy_lease.as_mut().ok_or(Error::State)?.restore(taken)
                },
                Err(copy) => {
                    self.copy = Some(copy);
                    return Err(Error::State);
                }
            }
        }
        if let Some(lease) = self.copy_lease.take() {
            if let Err(lease) = unsafe { lease.release() } {
                self.copy_lease = Some(lease);
                return Err(Error::State);
            }
        }
        if let Some(workers) = self.workers {
            unsafe { workers.stop_walks() }?;
        }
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
        self.program.is_none() && self.native.is_none()
    }
}

#[cfg(test)]
#[path = "runtime_tests.rs"]
pub(crate) mod tests;
