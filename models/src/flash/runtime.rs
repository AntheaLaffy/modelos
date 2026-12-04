// SPDX-License-Identifier: MIT
//! Flash's implementation of the OS runtime port, in caller-retained storage.
//!
//! Activation binds the actual recorder, mappings, device and worker rings.
//! Request retention and publication use that one binding throughout drainage.
use super::program::Registry;
use super::Model;
extern crate alloc;
use alloc::vec::Vec;
use modelos_core::{
    gpu::{
        channel::Channel,
        execution::GpuDevice,
        page_tables::Mapping,
        entry::DriverWindows,
        launch::LocalStorage,
        program::CopyOperands,
    },
    memory::{state::{KvDemand, kv::KvReservation}, Region, Version},
    model::{self as os_model, program::CompletedStep, CheckpointLayout, Runtime, StateCopy},
    step::{Node, Op, Step},
    Error, Phase, Result, Work,
};

mod composition;
mod native_execution;
mod native_frame;
mod native_inputs;
mod native_mtp;
mod native_window;
mod prompt;
pub(crate) use prompt::PromptBody;
pub use composition::{
    Composition, CompositionFrame, CompositionLayout, DeviceBuffer, DraftBatch, DraftRound,
    HostBuffer,
};
pub use native_execution::{NativeExecutionArguments, NativeExecutionFrame, NativeExecutionLayout};
pub(crate) use native_frame::{NativeLayerFrame, NativeLayerLayout};
pub(crate) use native_inputs::{
    NativeInputFrame, NativeInputLayout,
};
pub use native_mtp::NativeMtpLayout;
pub(crate) use native_mtp::{NativeMtpFrame, NativeMtpInput};
pub use native_window::NativeWindowLayout;
pub(crate) use native_window::{NativeWindowFrame, Stage};
use modelos_core::model::experts::resident::ResidentSources;

/// The prompt is copied at admission, retaining tokens across rounds.
struct Request<'a> {
    prompt: &'a mut [u32],
    count: usize,
    reservation: KvReservation,
    /// Native kernel address projection of the admitted reservation.
    bank: usize,
    /// The draft head's proposals for the window at `drafts_at`.
    drafts: [u32; MAX_WINDOW],
    draft_count: usize,
    drafts_at: u32,
}
/// The most rows a window runs (the Live port's own token count is 8).
const MAX_WINDOW: usize = 8;

/// Maximum prompt chunk storage; windows keep their independent row budget.
pub(crate) const MAX_PREFILL: usize = 512;
pub(crate) const PREFILL_ROWS: u32 = MAX_PREFILL as u32;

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

/// Flash's model-owned runtime, retained in the charged argument frame.
pub(crate) struct FlashSlot<'a> {
    composition: &'a Composition<'a>,
    native_execution: &'a NativeExecutionFrame<'a>,
    state_banks: [Option<&'a modelos_core::image::BankBinding<'a>>; MAX_REQUESTS],
    /// The context's own parsed model, borrowed: one parse of the Image
    /// serves both the activation port and this runtime.
    model: &'a Model<'a>,
    /// The bound device moves out when a drained Instance detaches.
    device: Option<GpuDevice<'a, 'a>>,
    #[cfg(target_os = "linux")]
    pub(crate) vendor: Option<crate::linux::Vendor<'a>>,
    queue_id: u32,
    requests: [Option<Request<'a>>; MAX_REQUESTS],
    /// Registry and driver geometry shared by the frame's recorded Programs.
    registry: Registry<'a>,
    windows: DriverWindows,
    local: LocalStorage,
    pub(crate) mappings: &'a [&'a Mapping],
    /// The CPU rings the activation gave this slot, device 1 of the round's
    /// Step: the walk's, where each round's per-layer walks run
    /// (`flash::walk`), and the helpers', which compute the CPU share with
    /// it (`walk::ASSIST`).
    cpu: Option<CpuRings<'a>>,
    copy_lease: Option<modelos_core::gpu::copy::Lease<'a>>,
    workers: &'a crate::activation::FlashContext<'a>,
    /// The context's reader of missed Expert blobs, served once a pass.
    filler: &'a super::walk::Filler,
    native: Option<prompt::PromptRound<'a>>,
    /// The draft table (draft policy): the last one-Request
    /// window's outcome for the draft policy, and the lookup drafts it
    /// wrote for the next window.
    draft_outcome: Option<modelos_core::engine::policy::DraftOutcome>,
    lookup: Option<Lookup>,
    prefill: bool,
    /// One-Request windows retired, over which the placement policy's
    /// `PcieAuto` reads the CPU pool's rate.
    alone_windows: u64,
}

/// A Flash slot's CPU device: the walk's ring (0) and one ring a helper. A
/// walk Op goes to the walk's ring; a helper's Op (`walk::ASSIST`, its index
/// in `rows.first`) to that helper's ring. Every ring has one slot, so a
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
            Op::Cpu { kernel, rows, .. } if kernel == super::walk::ASSIST => {
                1 + rows.first as usize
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
        let source = &self.filler.fills.source;
        let result = unsafe { source.poll(
            |layer, expert| self.model.expert_parts(layer, expert),
            |tag| self.filler.land_ple(tag),
            |reader| self.filler.serve_ple(reader),
        ) };
        self.filler.finish_ple_pass(result, source.busy());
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

/// Minimum COPY command capacity; reset geometry can require more.
pub const MAX_COPIES: usize = 512;

pub(super) use modelos_core::platform::envelope::now_ns;

// One rare-event line to the serial log at once: the OS's one `note`, with its
// one formatter and buffer (`modelos_core::log::fields`, `NOTE_LINE`). A
// round's preparation, its refusal and its fence are rare events, not
// per-token output.
pub(crate) use modelos_core::log::note;
#[cfg(test)]
use modelos_core::log::{fields as note_line, NOTE_LINE};

/// Storage for one Instance's request slots. The admitted count is the Live
/// port's own `slots.count`; the execution Layout bounds it by this array's length.
pub(crate) const MAX_REQUESTS: usize = 8;

impl<'a> FlashSlot<'a> {
    /// Activation supplies the model and its retained execution resources.
    pub(crate) fn new(
        model: &'a Model<'a>,
        device: Option<GpuDevice<'a, 'a>>,
        queue_id: u32,
        registry: Registry<'a>,
        windows: DriverWindows,
        local: LocalStorage,
        mappings: &'a [&'a Mapping],
        cpu: Option<CpuRings<'a>>,
        workers: &'a crate::activation::FlashContext<'a>,
        filler: &'a super::walk::Filler,
        composition: &'a Composition<'a>,
        native_execution: &'a NativeExecutionFrame<'a>,
        resident: ResidentSources<'a>,
        state_banks: [Option<&'a modelos_core::image::BankBinding<'a>>; MAX_REQUESTS],
    ) -> Self {
        unsafe { PromptBody::bind(model, composition, resident) };
        Self {
            composition,
            native_execution,
            state_banks,
            model,
            device,
            #[cfg(target_os = "linux")]
            vendor: None,
            queue_id,
            requests: [const { None }; MAX_REQUESTS],
            registry,
            windows,
            local,
            mappings,
            native: None,
            draft_outcome: None,
            lookup: None,
            prefill: false,
            alone_windows: 0,
            cpu,
            copy_lease: None,
            workers,
            filler,
        }
    }
    #[cfg(target_os = "linux")]
    pub(crate) fn bind_vendor(&mut self, driver: &'a crate::linux::Driver) {
        self.vendor = Some(crate::linux::Vendor::new(driver, true));
        unsafe {
            let body = &*self.composition.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'a>>();
            *body.vendor_copy.get() = Some(crate::linux::VendorCopy::new(driver));
        }
    }
    pub(super) fn clear_program(&mut self) -> Result<()> {
        #[cfg(target_os = "linux")]
        if let Some(vendor) = self.vendor.as_mut() { return vendor.clear(); }
        self.device.as_mut().ok_or(Error::State)?.clear_prepared();
        Ok(())
    }
    fn state_bank(&self, slot: usize) -> Option<&'a modelos_core::image::BankBinding<'a>> {
        self.state_banks.get(slot).copied().flatten()
    }
    /// SAVE freezes the current bank. RESTORE writes the root retained by
    /// Store into any unoccupied private bank, regardless of its prior contents.
    fn snapshot_bank(&self, work: Work, copy: StateCopy) -> Result<u32> {
        let index = work.handle.slot as usize;
        let request = self.requests[index].as_ref().ok_or(Error::State)?;
        let bank = request.bank as u32;
        if let StateCopy::Restore(_) = copy { return Ok(bank); }
        let version = self.request_version(request).checkpoint().map_err(|_| Error::Capacity)?;
        if version.position == 0 || matches!(copy, StateCopy::SavePrefix(n) if u64::from(n) != version.position) {
            return Err(Error::Capacity);
        }
        Ok(bank)
    }
    fn request_version(&self, request: &Request<'_>) -> Version {
        if request.reservation.writer().is_some() { Version::default() }
        else { request.reservation.version() }
    }
}

impl<'a> Runtime<'a> for FlashSlot<'a> {
    fn drafts(&mut self, work: Work) -> modelos_core::engine::policy::abi::Drafts {
        use modelos_core::engine::policy::abi::Drafts;
        let mut drafts = Drafts { outcome: self.draft_outcome.take().unwrap_or_default(), ..Drafts::EMPTY };
        let request = self.requests[work.handle.slot as usize].as_ref().unwrap();
        let start = work.position as usize;
        if self.requests.iter().flatten().count() != 1 || start < request.count
            || start >= request.prompt.len()
            || start as u64 + 2 * MAX_WINDOW as u64 > self.model.image().description().context {
            return drafts;
        }
        drafts.history = request.prompt.as_ptr();
        match self.next_drafts(work) {
            Some(count) => drafts.mtp_len = count,
            None => drafts.history_len = (start + 1) as u32,
        }
        drafts.widest = (MAX_WINDOW - 1) as u32;
        let max = self.model.live().draft.max_drafts as usize;
        if request.draft_count == max && request.drafts_at as usize == start && max < MAX_WINDOW {
            drafts.mtp[..max].copy_from_slice(&request.drafts[..max]);
            drafts.mtp_len = max as u32;
        }
        drafts
    }
    fn set_lookup(&mut self, work: Work, tokens: &[u32], matched: usize) {
        let index = work.handle.slot as usize;
        let count = tokens.len().min(MAX_WINDOW - 1);
        let mut l = Lookup {
            request: index,
            at: work.position,
            tokens: [0; MAX_WINDOW],
            count,
            matched,
        };
        l.tokens[..count].copy_from_slice(&tokens[..count]);
        self.lookup = Some(l);
    }
    fn queue_id(&self) -> u32 {
        self.queue_id
    }
    fn devices_mut(
        &mut self,
    ) -> (
        &mut (dyn modelos_core::engine::Device + 'a),
        Option<&mut dyn modelos_core::engine::Device>,
        Option<&mut dyn modelos_core::engine::Device>,
    ) {
        // The owner collects the prelude fence before handing COPY to the worker.
        let worker_copy = self.native.as_ref().is_some_and(|round| {
            let prelude = unsafe { &*self.composition.host_pointer(HostBuffer::Prelude).cast::<prompt::PreludeCopies>() };
            round.window.is_none() && (prelude.declared.list().1 == 0
                || prelude.done.load(core::sync::atomic::Ordering::Acquire) != 0)
        });
        let body = unsafe { &*self.composition.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'a>>() };
        #[cfg(target_os = "linux")]
        if let Some(vendor) = self.vendor.as_mut() {
            return (vendor, self.cpu.as_mut().map(|c| c as &mut dyn modelos_core::Device),
                if worker_copy { None } else { unsafe { &mut *body.vendor_copy.get() }.as_mut().map(|c| c as &mut dyn modelos_core::Device) });
        }
        (
            self.device
                .as_mut()
                .expect("a Flash slot's GpuDevice is bound at activation"),
            self.cpu
                .as_mut()
                .map(|c| c as &mut dyn modelos_core::engine::Device),
            if worker_copy { None } else { unsafe { &mut *body.copy.get() }.as_mut().map(|c| c as &mut dyn modelos_core::Device) },
        )
    }
    fn device_mut(&mut self) -> &mut GpuDevice<'a, 'a> {
        self.device
            .as_mut()
            .expect("a Flash slot's GpuDevice is bound at activation")
    }
    fn link(&mut self) -> u64 {
        self.device.as_mut().map_or(0, |d| d.channel().link())
    }
    fn training_mappings(&self) -> &'a [&'a Mapping] { self.mappings }
    fn reserve(&mut self, work: Work, prompt: &[u32], budget: u32) -> Result<()> {
        let index = work.handle.slot as usize;
        let context = self.native_execution.layout().sequence_capacity;
        let tokens = prompt.len() as u32 + budget;
        let (pool, memory) = self.workers.reservations.get();
        let reservation = unsafe { &mut *pool }.reserve(unsafe { &mut *memory },
            work.handle, KvDemand { request: work.request, tokens })?;
        let bank = (reservation.slot(0) - 1) as usize / context as usize;
        // SAFETY: the admitted index is below the bank count and has no retained
        // sequence borrow. Its context-sized partition is distinct from other
        // Requests, device ports and checkpoint keys. Only this Request borrows
        // it until release/detach; the charged Object stays pinned for all users.
        let copy = unsafe {
            let frame = self.native_execution;
            core::slice::from_raw_parts_mut(
                frame.cpu(frame.layout.sequences).as_mut_ptr().cast::<u32>().add(index * context as usize),
                context as usize,
            )
        };
        copy[..prompt.len()].copy_from_slice(prompt);
        self.requests[index] = Some(Request {
            bank,
            prompt: copy,
            count: prompt.len(),
            reservation,
            drafts: [0; MAX_WINDOW],
            draft_count: 0,
            drafts_at: 0,
        });
        Ok(())
    }
    /// The retained copy, never the scheduler's reusable buffer.
    fn prompt(&self, work: Work) -> Result<&[u32]> {
        let request = self.requests[work.handle.slot as usize].as_ref().ok_or(Error::Invalid)?;
        Ok(&request.prompt[..request.count])
    }
    /// A token published into this Request by a successfully drained window.
    fn committed_output(&self, work: Work) -> Result<Option<u32>> {
        let request = self.requests[work.handle.slot as usize].as_ref().unwrap();
        let rows = if (work.position as usize) < request.count {
            work.count
        } else {
            1
        };
        let at = work.position + rows;
        if self.request_version(request).position < u64::from(at) {
            return Ok(None);
        }
        Ok(Some(request.prompt[at as usize]))
    }
    fn consumed(&self, work: Work) -> Result<&[u32]> {
        let request = self.requests[work.handle.slot as usize].as_ref().unwrap();
        let version = self.request_version(request);
        Ok(&request.prompt[..if version.position != 0 { version.position as usize } else { request.count }])
    }
    fn release(&mut self, work: Work) -> Result<()> {
        let index = work.handle.slot as usize;
        let request = self.requests[index].take().ok_or(Error::State)?;
        let (pool, memory) = self.workers.reservations.get();
        unsafe { &mut *pool }.release(unsafe { &mut *memory }, request.reservation);
        Ok(())
    }
    fn set_placement(&mut self, table: modelos_core::engine::policy::abi::Placement) {
        self.prefill = table.prefill != 0;
        self.filler.set_placement(table);
        // The Instance writes a table between Steps on the owner core,
        // where a smaller keep share gives its surplus back.
        unsafe { self.filler.fills.source.hold_keep_share(table.keep(), |key| {
            let experts = self.model.experts();
            let per = experts.experts();
            experts.initial(key as u32 / per, key as u32 % per).ok()
                .and_then(|initial| initial.preferred.checked_sub(1)).unwrap_or(u32::MAX)
        }) };
    }
    fn join_policy(&self) -> Option<modelos_core::model::join::Bank<'_>> {
        Some(self.composition.join_bank())
    }
    fn access_view(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<Option<modelos_core::memory::access::StateView<'_>>> {
        let model = self.model;
        let raw = model.state()?;
        for (slot, bank) in self.state_banks.iter().enumerate() {
            let Some(bank) = bank else {
                continue;
            };
            let schema = model.slot_schema(slot as u32);
            let mut canonical = (schema.ranges() == 0).then_some(address);
            for index in 0..schema.ranges() {
                let (slot_zero, selected, region_bytes) = schema.range(index);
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
            let Some((index, region)) = raw.access_region_index(canonical, bytes, model.access_count)
            else {
                continue;
            };
            let counters = self.composition.state_counts();
            let stride = counters.len() / self.native_execution.layout().banks as usize;
            return Ok(Some(modelos_core::memory::access::StateView {
                range: bank
                    .range(region.address, region.bytes)
                    .map_err(|_| Error::Invalid)?,
                bank: slot as u32,
                role: region.role,
                layer: region.layer,
                counter: counters.get(slot * stride + index),
            }));
        }
        Ok(None)
    }
    fn state_counts(&self) -> Option<&[modelos_core::memory::access::StateCounter]> {
        Some(self.composition.state_counts())
    }
    fn read_join(&self, join: &mut modelos_core::engine::policy::abi::Join, batch: &[Work], plan: modelos_core::engine::policy::batch::BatchIntent<'_>) {
        use modelos_core::engine::policy::StepRound;
        let prompt = plan.round == StepRound::Prefill;
        join.window = u32::from(plan.round == StepRound::Window);
        let work = batch[0];
        let request = self.requests[work.handle.slot as usize].as_ref().unwrap();
        let rows = if (work.position as usize) < request.count {
            work.count
        } else { plan.request_passes().next().unwrap()[0].target_rows };
        join.pcie_supported = u32::from(prompt || (join.window != 0 && request.bank == 0
            && unsafe { &*self.native_execution.captured.get() }.get(rows.saturating_sub(1) as usize).is_some_and(Option::is_some)));
        join.room = self.model.live().plan.staging_cap.min(if prompt { 2 * super::walk::prompt::GROUP as u32 } else { 64 });
    }
    fn placement_counters(&self) -> Option<modelos_core::engine::policy::Counters> {
        let filler = self.filler;
        Some(modelos_core::engine::policy::Counters {
            alone_windows: self.alone_windows,
            decode_windows: filler.decode_windows(),
            pool_ns: filler.fills.pool_ns.load(core::sync::atomic::Ordering::Relaxed),
            pool_jobs: filler.fills.pool_jobs.load(core::sync::atomic::Ordering::Relaxed),
            blob_bytes: filler.fills.source.tier.slot_bytes(0),
            pcie_image: filler.fills.pcie_image.load(core::sync::atomic::Ordering::Relaxed),
        })
    }
    fn fill(&self) -> (u64, u64) {
        self.filler.fills.source.fill()
    }
    fn policy_sources(&self) -> (&[u8; modelos_core::engine::policy::abi::JOIN_BITS], &[u8; modelos_core::engine::policy::abi::JOIN_BITS]) {
        self.filler.sources()
    }
    fn read_swaps(&self, swaps: &mut modelos_core::engine::policy::abi::Swaps) -> bool {
        self.filler.read_swaps(swaps)
    }
    fn write_swaps(&self, swaps: &modelos_core::engine::policy::abi::Swaps) {
        self.filler.write_swaps(swaps);
    }
    fn program_capacity(&self) -> (usize, usize) {
        self.model.graph.program_capacity()
    }
    fn program_facts<'p>(
        &self, _phase: Phase,
        ready: &mut [modelos_core::engine::policy::batch::ReadyRequest],
        demands: &mut [modelos_core::engine::policy::batch::PassDemand],
        limits: &'p mut [modelos_core::engine::policy::batch::PassLimit],
    ) -> Result<(usize, modelos_core::engine::policy::batch::TokenBudget<'p>)> {
        use modelos_core::engine::policy::{batch::*, StepRound};
        let single = ready.len() == 1 && self.requests.iter().flatten().count() == 1;
        let window_shape = self.model.graph.shape_class(if single { super::arch::EXECUTION_CLASS }
            else { super::arch::SLOTS_CLASS }).ok_or(Error::Invalid)?;
        let window = window_shape.passes().next().unwrap().rows;
        let mut round = if single { StepRound::Window } else { StepRound::Slots };
        let mut capacity = window;
        if ready.len() == 1 && self.prefill {
            let request = self.requests[ready[0].work.handle.slot as usize].as_ref().unwrap();
            if (request.count as u32).saturating_sub(ready[0].work.position) > window
                && self.state_bank(request.bank).is_some() {
                round = StepRound::Prefill;
                capacity = self.model.graph.shape_class(super::arch::PREFILL_CLASS).unwrap().passes().next().unwrap().rows;
            }
        }
        let each = if round == StepRound::Slots { 1 } else { capacity };
        let shape = if round == StepRound::Prefill {
            self.model.graph.shape_class(super::arch::PREFILL_CLASS).ok_or(Error::Invalid)?
        } else { window_shape };
        let passes = shape.passes().len();
        let context = self.model.image().description().context;
        let mut used = 0;
        for ready in ready.iter_mut() {
            let item = ready.work;
            let request = self.requests[item.handle.slot as usize].as_ref().unwrap();
            let left = (request.count as u32).saturating_sub(item.position);
            let useful = if left == 0 { 1 } else {
                ready.ready_tokens.min(left).min(capacity)
                    .min(each)
                    .min(if round == StepRound::Prefill { left - 1 } else { left })
            };
            ready.ready_tokens = useful;
            // C4 chooses proposals after it has admitted each Request's next
            // useful input. Advice names available tokens, never spare rows.
            let (drafts, proposals) = if single && left == 0
                && u64::from(item.position) + u64::from(window_shape.candidates) * 2 <= context
            {
                let drafts = self.model.live().draft.max_drafts;
                let proposals = self.next_drafts(item).unwrap_or_else(|| self.lookup.filter(|l| l.request == item.handle.slot as usize
                    && l.at == item.position).map_or_else(|| {
                        if request.draft_count == drafts as usize && request.drafts_at == item.position {
                            drafts
                        } else { 0 }
                    }, |l| l.count as u32));
                (drafts, proposals)
            } else { (0, 0) };
            for rows in core::iter::once(useful).chain((2..=1 + proposals).rev()) {
                for pass in shape.passes() {
                    let physical = rows + if pass.id == 1 { drafts } else { 0 };
                    demands[used] = PassDemand {
                        request: ready.work.handle, pass: pass.id, target_rows: physical,
                        target_query_work: u64::from(physical) * if pass.id == 0 {
                            u64::from(item.position) + u64::from(rows)
                        } else { context },
                    };
                    used += 1;
                }
            }
        }
        for (pass, limit) in shape.passes().zip(limits.iter_mut()) {
            let rows = pass.rows;
            *limit = PassLimit {
                pass: pass.id, physical_rows: rows,
                query_work: u64::from(rows) * context,
                per_request_rows: if pass.id == 0 { each } else { rows },
            };
        }
        Ok((used, TokenBudget {
            round, useful_tokens: u64::from(capacity), passes: &limits[..passes],
            batch_slots: shape.batch_slots,
        }))
    }
    /// Each bank group carries its own known prompt or sampled decode input.
    fn mixed(&self) -> bool { true }
    fn program_slots(&self) -> &'a os_model::program::BindingSlots<'a> {
        self.native_execution.preparation.slots()
    }
    fn prepare_program_step(
        &mut self, _phase: Phase, batch: &[Work], intent: modelos_core::engine::policy::batch::BatchIntent<'_>,
        slot: &mut os_model::program::SlotLease<'a, 'a>,
    ) -> Result<()> {
        use modelos_core::engine::policy::StepRound;
        let prompt = intent.round == StepRound::Prefill;
        let solo = intent.round == StepRound::Window;
        let passes = intent.request_passes().next().unwrap();
        use prompt::native_batch::{Group, NativeBatch};
        // The Planner admitted these input intervals and total row capacity.
        let work = batch[0];
        let retained = self.requests[work.handle.slot as usize].as_ref().unwrap();
        let bank = self.state_bank(retained.bank).ok_or(Error::State)?;
        let mut banks = [super::vocabulary::BankGroup { bank, first: 0, rows: 0 }; MAX_REQUESTS];
        let mut plan = NativeBatch {
            groups: [None; MAX_REQUESTS], rows: 0,
            tokens: [0; MAX_WINDOW], positions: [0; MAX_WINDOW],
            previous: [[-1; 2]; MAX_WINDOW],
            drafts: passes.get(1).map_or(0, |p| p.target_rows - passes[0].target_rows),
            lookup: None,
        };
        for (index, &work) in batch.iter().enumerate() {
            let request = work.handle.slot as usize;
            let r = self.requests[request].as_ref().ok_or(Error::State)?;
            let known = (work.position as usize) < r.count;
            let rows = if known { work.count } else if solo { passes[0].target_rows } else { 1 };
            let preceding = self.native.as_ref().and_then(|r| r.groups.iter().flatten().find(|g| g.work.handle == work.handle));
            let bank = r.bank;
            let lookup = if solo && !known {
                self.lookup.filter(|l| l.request == request && l.at == work.position && rows > 1)
            } else {
                None
            };
            plan.lookup = lookup.map(|l| l.matched);
            let end = work.position + rows;
            let first = plan.rows;
            plan.rows += rows;
            for j in 0..if prompt { 0 } else { rows } {
                let row = (first + j) as usize;
                plan.positions[row] = work.position + j;
                if known {
                    plan.tokens[row] = r.prompt[(work.position + j) as usize];
                    plan.previous[row] = core::array::from_fn(|i| (work.position + j)
                        .checked_sub(2 - i as u32).map_or(-1, |at| r.prompt[at as usize] as i32));
                } else if let Some(lookup) = lookup.filter(|_| j != 0) {
                    plan.tokens[row] = lookup.tokens[j as usize - 1];
                }
            }
            banks[index] = super::vocabulary::BankGroup { bank: self.state_bank(bank).unwrap(), first, rows };
            plan.groups[index] = Some(Group {
                work,
                bank,
                first,
                rows,
                known,
                answer: if known && (end as usize) < r.count {
                    Some(r.prompt[end as usize])
                } else {
                    None
                },
                reset: r.reservation.version().valid == 0 && preceding.is_none(),
            });
        }
        let draft = if prompt && self.model.composed_draft_declared() {
            let window = self.model.window_cells;
            let first_needed = if window > 0 { (retained.count as u64).saturating_sub(window.saturating_add(64)) } else { 0 };
            unsafe { self.composition.draft_round(self.model, work, first_needed) }?
        } else { None };
        let captured = if solo && retained.bank == 0 {
            unsafe { &*self.native_execution.captured.get() }.get((plan.rows - 1) as usize).copied().flatten()
        } else { None };
        let frame = self.native_execution;
        let window = if prompt { None } else { Some(unsafe {
            NativeWindowFrame::initialize_rows(&frame.layout.window,
                frame.inputs.for_rows(plan.rows, frame.layout.window.capacity), solo && plan.rows == 1,
                frame.cpu.as_ptr().cast::<u8>().cast_mut(),
                frame.host.sub(frame.layout.window_host.offset, frame.layout.window_host.bytes),
                frame.workspace.sub(frame.layout.window_device.offset, frame.layout.window_device.bytes))
        }) };
        let generated = if solo && !plan.groups[0].unwrap().known && frame.layout.mtp.is_some() { plan.drafts } else { 0 };
        let draft_shape = if solo { (generated, 0) } else { draft.as_ref().map_or((0, 0), |d| (d.capacity, d.rows)) };
        let mut key = modelos_core::model::graph::TemplateKey {
            shape: if prompt { super::arch::PREFILL_CLASS } else if solo { super::arch::EXECUTION_CLASS } else { super::arch::SLOTS_CLASS },
            mask: u32::MAX, dimensions: [0; 20],
        };
        key.dimensions[..4].copy_from_slice(&[u64::from(plan.rows),
            u64::from(draft_shape.0) | (u64::from(draft_shape.1) << 32),
            captured.map_or(0, |entry| u64::from(entry.0) + 1),
            u64::from(solo && plan.rows == 1) | (u64::from(prompt) << 2)
                | (u64::from(solo) << 3) | (u64::from(solo && plan.rows > 1 && plan.groups[0].unwrap().known) << 4)]);
        // Join is published at seal. Retain either immutable native source now;
        // boxed templates stay put even when the cache grows for another shape.
        let mut templates = [None; 2];
        for (variant, template) in templates.iter_mut().enumerate() {
            let mut candidate = key;
            candidate.dimensions[3] |= (variant as u64) << 1;
            *template = unsafe { frame.preparation.cached(&candidate,
                #[cfg(target_os = "linux")] None, None, &[]) }?.0;
        }
        unsafe {
            let cpu = slot.aliases().extra.as_mut_ptr().cast::<u8>();
            cpu.add(crate::activation::preparation::StepStorage::new::<prompt::PreparedRound<'_>>().frame)
                .cast::<prompt::PreparedRound<'a>>().write(prompt::PreparedRound { plan, draft, captured, window, key, templates, banks });
        }
        Ok(())
    }
    fn seal_program_step(
        &mut self,
        _phase: Phase,
        mut step: modelos_core::step::Step<'a>,
        plan: (modelos_core::engine::policy::batch::BatchIntent<'_>, os_model::program::SlotLease<'a, 'a>),
        checkout: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<os_model::program::ProgramStep<'a>> {
        let bound = self.seal_round(&mut step, plan.1, checkout)
            .inspect_err(|error| {
                note(b"ROLE_FLASH_PREPARE site=", &[(b"", 1), (b" code=", *error as u64)]);
            })?;
        Ok(unsafe { bound.prepare_step(step, None) })
    }
    /// Drain the round, and when the caller publishes, read the tokens the
    /// graph left in the `out` role's cells.
    ///
    /// State and emitted tokens publish only after the matching successful drain.
    fn retire(&mut self, proof: CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        self.release_copy()?;
        self.clear_program()?;
        unsafe { self.filler.finish_prompt_inputs() }?;
        if proof.succeeded() {
            let r = self.native.as_mut().ok_or(Error::State)?;
            if let (Some(window), Some(tail)) = (r.window.filter(|window| !window.self_commits()), r.native_tail.as_mut()) {
                tail.keep = window.accepted_keep()?;
            }
            if r.device_plan {
                let error = self.native_execution.readbacks.get()[1];
                if unsafe { &*error.cast::<core::sync::atomic::AtomicU32>() }.swap(0, core::sync::atomic::Ordering::AcqRel) != 0 {
                    return Err(Error::Engine);
                }
            }
            self.publish_native_batch(&proof, out)?;
            let r = self.native.as_ref().ok_or(Error::State)?;
            if let Some(tail) = r.native_tail.as_ref().filter(|t| !t.known) {
                self.draft_outcome = Some(modelos_core::engine::policy::DraftOutcome {
                    flags: u32::from(tail.lookup.is_some()),
                    rows: r.inputs.rows(),
                    accepted: tail.keep - 1,
                    matched: tail.lookup.unwrap_or(0) as u32,
                    ms: now_ns().saturating_sub(tail.started) as f64 / 1e6,
                });
                self.alone_windows += 1;
            }
        }
        let r = self.native.as_ref().ok_or(Error::State)?;
        let decode = r.groups.iter().flatten().any(|g| !g.known);
        for group in r.groups.iter().flatten() {
            unsafe { self.requests[group.work.handle.slot as usize].as_ref().unwrap().reservation.release_writer_after_fence() };
        }
        self.native = None;
        self.filler.land_swaps(decode);
        Ok(())
    }

    /// Store fenced the complete frozen root into this private bank. Future
    /// appends own these pages independently of the retained Snapshot.
    unsafe fn restore(
        &mut self,
        work: Work,
        version: &Version,
        done: &os_model::program::CompletedStep<'_>,
    ) -> Result<()> {
        self.requests[work.handle.slot as usize].as_ref().unwrap().reservation.restore_after_fence(done, version);
        Ok(())
    }
    /// The existing Snapshot Object owns running state, positional KV and maps.
    fn checkpoint_layout(&self, work: Work, copy: StateCopy) -> Result<Option<CheckpointLayout>> {
        let Ok(_) = self.snapshot_bank(work, copy) else {
            return Ok(None);
        };
        let version = match copy {
            StateCopy::Restore(version) => version,
            _ => self.request_version(self.requests[work.handle.slot as usize].as_ref().unwrap()),
        };
        let (count, payload_bytes) = self.model.state()?.checkpoint_regions(version.position, &mut [])?;
        Ok(Some(CheckpointLayout {
            version,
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
        layout: CheckpointLayout,
        _schema: &mut [u8],
        regions: &mut [Region],
    ) -> Result<()> {
        let bank = self.state_bank(self.snapshot_bank(work, copy)? as usize).ok_or(Error::State)?;
        self.model.state()?.checkpoint_regions(layout.version.position, regions)?;
        bank.project(regions).map_err(|_| Error::Invalid)
    }
    fn version(&self, work: Work) -> Result<Version> {
        Ok(self.request_version(self.requests[work.handle.slot as usize].as_ref().unwrap()))
    }
    /// Park: the drained slot hands its channel back to the Image's owner.
    fn detach(&mut self) -> Result<Channel<'a>> {
        self.release_copy()?;
        unsafe { self.workers.stop_walks() }?;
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
        self.native.is_none()
    }
}

#[cfg(test)]
#[path = "runtime_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "runtime/captured_tests.rs"]
mod captured_tests;
