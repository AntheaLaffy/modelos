// SPDX-License-Identifier: MIT
//! Flash's implementation of the OS runtime port, in caller-retained storage.
//!
//! The round is the model's own: `Forward` names the stages and the Expert
//! walks, and `prepare` publishes exactly the Ops it emits, in its order.
//! Nothing here allocates a Step or a transport, and no round is invented
//! from a caller's configuration.
use super::forward::{self, Expert, FlashRound, Forward};
use super::prompt_step::{self, Stage};
use crate::qwen3::execution::Readback;
use super::Model;
use super::program::{Program as Compiled, Registry};
use modelos_core::{
    engine::prompt::{MAX_LAYERS, MAX_STAGES},
    gpu::{
        channel::Channel,
        execution::{GpuDevice, Key},
        page_tables::Mapping,
        program::Storage,
    },
    step::ROUND_NODES,
    memory::state::Version,
    model::{self as os_model, DrainedStep, ProgramInfo, Runtime},
    step::{self, Node, Op},
    ActivationStep, Error, Image, Phase, Result, Work,
};

/// What a Flash request needs across a round: its prompt and output budget.
///
/// The prompt is copied at admission, so the scheduler's reusable buffer is
/// not retained, and the budget is what `sample` bounds. Both live here
/// because Flash commits per token, with no KV page to reserve.
struct Request {
    work: Work,
    prompt: [u32; MAX_PROMPT],
    count: usize,
    budget: u32,
}

/// Storage for one request's prompt. This is an array's length, not a
/// policy: the admitted limit is the Image's own context, read at `load`.
pub const MAX_PROMPT: usize = 4096;

/// Flash's model-owned runtime, retained in the charged argument frame.
pub struct FlashSlot<'a> {
    activation_id: u64,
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
    requests: [Option<Request>; MAX_REQUESTS],
    /// The longest prompt and the request count this slot admits. They come
    /// from the Image (its context, `plan.cap`) at `load`; before a model is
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
    /// The round's compiled Program, held until its Step drains.
    program: Option<Compiled<'a, 'a>>,
    /// Owner passes that found this round's Program still running; at a few
    /// counts the slot names its last completed launch.
    passes: u64,
    /// The CPU ring the activation gave this slot: each round's per-layer
    /// walks run there (`flash::walk`), device 1 of the round's Step.
    cpu: Option<modelos_core::engine::worker::CpuDevice<'a, 1>>,
    /// The context's reader of missed Expert blobs, served once a pass.
    filler: Option<&'a super::walk::Filler>,
    /// Whether this activation's VRAM-tier banks hold their initial content
    /// yet (`round_copies`).
    uploaded: core::cell::Cell<bool>,
}

/// The copies a round can start with: one per VRAM-tier bank (the Image has
/// 258), or one per slot state range.
pub const MAX_COPIES: usize = 512;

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
pub fn ram_view(mappings: &[&Mapping], va: u64, bytes: u64) -> Result<*mut u8> {
    let mapping = mappings
        .iter()
        .find(|m| {
            va >= m.virtual_address()
                && va - m.virtual_address() < m.bytes()
                && bytes <= m.bytes() - (va - m.virtual_address())
        })
        .ok_or(Error::Invalid)?;
    let offset = mapping.object_offset() + (va - mapping.virtual_address());
    let base = unsafe { modelos_core::platform::objects::ram_cpu_address(mapping.object(), offset + bytes) };
    if base.is_null() {
        return Err(Error::Invalid);
    }
    Ok(unsafe { base.add(offset as usize) })
}

/// The two staging mappings: the graph body's tensor and control arenas,
/// mapped whole (`flash_residency`), which hold the VRAM-tier banks' initial
/// content in RAM. Each is the mapping of its class arena's own Object (the
/// one a RAM-tier bank's mapping names) from offset 0 over the whole class;
/// a bank's own mapping starts at its bank base instead.
fn staging<'m>(model: &super::Model<'_>, mappings: &[&'m Mapping]) -> Option<[&'m Mapping; 2]> {
    let image = model.image();
    let mut found = [None, None];
    for (c, class) in [&image.tensors, image.controls()].into_iter().enumerate() {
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
        found[c] = mappings
            .iter()
            .copied()
            .find(|m| m.object() == arena && m.object_offset() == 0 && m.bytes() >= end);
    }
    Some([found[0]?, found[1]?])
}

/// For `bytes` at `va` inside a VRAM-tier bank (`tier` 1), the GPU address of
/// that bank's initial content in its staging arena; `None` for any other VA.
pub fn staging_address(model: &super::Model<'_>, mappings: &[&Mapping], va: u64, bytes: u64) -> Option<u64> {
    let arenas = staging(model, mappings)?;
    let image = model.image();
    for (class, tensors) in [&image.tensors, image.controls()].into_iter().enumerate() {
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b).ok()?;
            if bank.tier != 1 {
                continue;
            }
            for a in 0..bank.aliases {
                let alias = tensors.alias(bank.alias + a).ok()?;
                if va >= alias.va && bytes <= bank.bytes && va - alias.va <= bank.bytes - bytes {
                    let base = modelos_core::image::bank_base(tensors, b).ok()?;
                    return Some(arenas[class].virtual_address() + base + (va - alias.va));
                }
            }
        }
    }
    None
}

/// A CPU pointer to `bytes` at `va`: the bank itself where it is in RAM, the
/// RAM copy of a bank the activation placed in VRAM. Only the walk's
/// residency table is written through a copy, before the first round
/// uploads it.
pub fn host_view(model: &super::Model<'_>, mappings: &[&Mapping], va: u64, bytes: u64) -> Result<*mut u8> {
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

/// One line to the serial log at once. A round's preparation, its refusal
/// and its fence are rare events, not per-token output.
pub(super) fn note(label: &[u8], values: &[(&[u8], u64)]) {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    {
        use modelos_core::log::{put, put_hex, ring};
        let mut line = [0u8; 320];
        let mut at = put(&mut line, 0, label);
        for (name, value) in values {
            at = put(&mut line, at, name);
            at = put_hex(&mut line, at, *value);
        }
        at = put(&mut line, at, b"\n");
        ring::record(&line[..at]);
        unsafe { ring::flush() };
    }
    #[cfg(not(all(feature = "kernel", target_os = "none")))]
    let _ = (label, values);
}

/// Storage for one Instance's request slots. The admitted count is the Live
/// port's own `plan.cap`; this is the array's length.
pub const MAX_REQUESTS: usize = 8;

impl<'a> FlashSlot<'a> {
    /// A slot for the model an admitted context parsed. No device is bound
    /// and nothing is published; `load` is the first thing that can refuse.
    pub fn new(
        activation_id: u64,
        model: &'a Model<'a>,
        device: GpuDevice<'a, 'a>,
        output: Readback<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        cpu: Option<modelos_core::engine::worker::CpuDevice<'a, 1>>,
        filler: Option<&'a super::walk::Filler>,
    ) -> Self {
        Self {
            activation_id,
            model: Some(model),
            output: Some(output),
            output_address: model.live().roles.out.va,
            device: Some(device),
            requests: [const { None }; MAX_REQUESTS],
            longest_prompt: MAX_PROMPT,
            request_capacity: MAX_REQUESTS,
            prepared: None,
            stages: [Stage { layer: 0, program: 0, kind: super::Layer::Gdn }; MAX_STAGES],
            walks: [Expert::EMPTY; MAX_LAYERS],
            serial: 0,
            registry: Some(registry),
            storage: Some(storage),
            mappings,
            program: None,
            passes: 0,
            uploaded: core::cell::Cell::new(false),
            cpu,
            filler,
        }
    }
    /// A slot with no device: the state a context holds before activation
    /// binds one, and the state a caller can drive requests through without a
    /// GPU. Only `device_mut` distinguishes it.
    /// The owner polls this round's devices once a pass. A round that runs for
    /// many passes names how far its launches got.
    fn note_waiting(&mut self) {
        if let Some(program) = self.program.as_ref() {
            self.passes += 1;
            if matches!(self.passes, 0x10_0000 | 0x40_0000 | 0x100_0000 | 0x400_0000) {
                // The window's rendezvous words: how far the doorbell rang
                // (seq) and how far the CPU walks answered (flags).
                let roles = &self.model().live().roles;
                let word = |va: u64| {
                    ram_view(self.mappings, va, 4)
                        .map_or(u64::MAX, |p| u64::from(unsafe { p.cast::<u32>().read_volatile() }))
                };
                note(b"ROLE_FLASH_ROUND waiting serial=", &[(b"", self.serial), (b" passes=", self.passes),
                    (b" completed=", u64::from(program.progress().unwrap_or(0))),
                    (b" kernels=", program.recording().kernels as u64),
                    (b" seq=", word(roles.seq.va)), (b" flag=", word(roles.flag.va)),
                    (b" flag_a=", word(roles.flag_a.va)), (b" flag_b=", word(roles.flag_b.va))]);
                // Where the walk is and what the owner has read for it.
                if let Some(filler) = self.filler {
                    let f = filler.state();
                    note(b"ROLE_FLASH_FILLS requested=", &[(b"", u64::from(f.requested)),
                        (b" filled=", u64::from(f.filled)), (b" layer=", u64::from(f.layer)),
                        (b" count=", u64::from(f.count)), (b" failed=", u64::from(f.failed)),
                        (b" progress=", u64::from(f.progress)), (b" refused=", u64::from(f.refused)),
                        (b" cursor=", u64::from(f.cursor)), (b" reads=", f.reads), (b" site=", u64::from(f.site))]);
                }
            }
        }
    }
    /// The rows of the largest `window` template, which bounds one round.
    /// A slot with no model has no templates; it keeps the storage's bound.
    fn largest_window(&self) -> Result<u32> {
        let Some(model) = self.model else {
            return Ok(MAX_REQUESTS as u32);
        };
        let graphs = &model.image().graphs;
        let mut rows = 0;
        for index in 0..graphs.count() {
            let template = graphs.get(index).map_err(|_| Error::Invalid)?;
            if template.kind() == 0 {
                rows = rows.max(template.rows());
            }
        }
        if rows == 0 {
            return Err(Error::Invalid);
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
    fn stage_inputs(&self, batch: &[Work], span: u64) -> Result<()> {
        let [work] = batch else { return Err(Error::Capacity) };
        let index = self.slot(*work)?;
        let request = self.requests[index].as_ref().ok_or(Error::State)?;
        let live = self.model().live();
        let roles = &live.roles;
        let shape = live.shape;
        let (heads, kv_heads, index_heads, block, top_k) = (shape[0], shape[1], shape[4], shape[6], shape[7]);
        let max_t = roles.tok.bytes / 4;
        let rows = u64::from(work.count);
        if rows == 0 || rows > span || span > max_t || block == 0
            || roles.commit.bytes < 40
            || roles.step.bytes < max_t * 16
            || roles.pos.bytes < max_t * (heads + kv_heads + index_heads) * 4
        {
            return Err(Error::Invalid);
        }
        let tok = self.port(roles.tok.va, max_t * 4)?.cast::<i32>();
        let step = self.port(roles.step.va, max_t * 16)?.cast::<i32>();
        let pos = self.port(roles.pos.va, max_t * (heads + kv_heads + index_heads) * 4)?.cast::<i32>();
        let token_of = |at: u64| match request.prompt.get(at as usize) {
            Some(&token) if (at as usize) < request.count => token,
            _ => work.token,
        };
        let last = token_of(u64::from(work.position) + rows - 1);
        for t in 0..span {
            let at = u64::from(work.position) + t;
            let token = if t < rows { token_of(at) } else { last };
            let n_kv = at + 1;
            unsafe {
                tok.add(t as usize).write_volatile(token as i32);
                for (k, value) in [at, n_kv, n_kv / block, n_kv.min(top_k + block - 1)].into_iter().enumerate() {
                    step.add((t * 4) as usize + k).write_volatile(value as i32);
                }
                for h in 0..heads {
                    pos.add((t * heads + h) as usize).write_volatile(at as i32);
                }
                let keys = pos.add((max_t * heads) as usize);
                for h in 0..kv_heads {
                    keys.add((t * kv_heads + h) as usize).write_volatile(at as i32);
                }
                let indexer = keys.add((max_t * kv_heads) as usize);
                for h in 0..index_heads {
                    indexer.add((t * index_heads + h) as usize).write_volatile(at as i32);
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
                let at = if t < rows { (u64::from(work.position) + t) as i32 } else { -1 };
                commit.add(2 + t as usize).write_volatile(at);
            }
        }
        for role in [roles.seq, roles.flag, roles.flag_a, roles.flag_b, roles.plan_err] {
            unsafe { self.port(role.va, 4)?.cast::<u32>().write_volatile(0) };
        }
        // A missed Expert the walk does not compute contributes nothing.
        unsafe { core::ptr::write_bytes(self.port(roles.ymiss.va, roles.ymiss.bytes)?, 0, roles.ymiss.bytes as usize) };
        // The window's PLE rows, each token with its two predecessors, for
        // the owner to read into the `ple` port before layer 0's walk returns
        // (Strata `Verifier::stage_batch`: `ngram_rows`, then `gather_batch`).
        // A predecessor is the prompt's token or one the Request emitted
        // (recorded when its round was staged); past the sequence the
        // array holds, it reads as missing.
        if let Some(filler) = self.filler {
            use super::{ple, walk::MAX_ROWS};
            let position = u64::from(work.position);
            let token_at = |q: i64| -> i32 {
                if q < 0 || q as usize >= MAX_PROMPT {
                    -1
                } else if (q as usize) < request.count || (q as u64) < position {
                    request.prompt[q as usize] as i32
                } else if (q as u64) < position + rows {
                    work.token as i32
                } else {
                    -1
                }
            };
            let bytes = rows * (ple::HEADS * ple::HEAD_DIM * 4) as u64;
            if rows as usize > MAX_ROWS || roles.ple.bytes < bytes {
                return Err(Error::Invalid);
            }
            let mut staged = [0u32; MAX_ROWS * ple::HEADS];
            for t in 0..rows as usize {
                let at = (position + t as u64) as i64;
                let mut out = [0u32; ple::HEADS];
                ple::rows(token_at(at), [token_at(at - 2), token_at(at - 1)], &mut out);
                staged[t * ple::HEADS..(t + 1) * ple::HEADS].copy_from_slice(&out);
            }
            filler.begin_ple(&staged[..rows as usize * ple::HEADS], self.port(roles.ple.va, bytes)?.cast())?;
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    /// The Image's payload spans inside slot 0's state ranges, each as its
    /// VA and length, in one fixed order (bank, span, range).
    fn slot_payload(&self, mut each: impl FnMut(u64, u64) -> Result<()>) -> Result<()> {
        use modelos_core::image::Initialization;
        let slot = self.model().slot_schema(0)?;
        let tensors = &self.model().image().tensors;
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b).map_err(|_| Error::Invalid)?;
            let base = tensors.alias(bank.alias).map_err(|_| Error::Invalid)?.va;
            for s in bank.first..bank.first + bank.count {
                let span = tensors.initialization(s).map_err(|_| Error::Invalid)?;
                if !matches!(span.source, Initialization::Payload(_)) {
                    continue;
                }
                for r in 0..slot.ranges() {
                    let range = slot.range(r).map_err(|_| Error::Invalid)?;
                    let lo = (base + span.offset).max(range.canonical);
                    let hi = (base + span.offset + span.bytes).min(range.canonical + range.bytes);
                    if lo < hi {
                        each(lo, hi - lo)?;
                    }
                }
            }
        }
        Ok(())
    }
    /// The copies a round starts with, into `copies`, and how many.
    ///
    /// The first round of an activation uploads the VRAM-tier banks the
    /// activation placed in VRAM (tier 1: the capture's device allocations,
    /// 6.5 GiB in all) from their initial content in the staging arena. A
    /// Request's first round puts slot 0's state ranges, which the window
    /// reads and writes in place, back to that initial content: zero, plus
    /// the captured tables inside them (ranges 1 to 3 hold 2.4 MiB, such as
    /// the `[0, 1, 2, ...]` map at the start of range 1). A range in VRAM is
    /// copied from the staging arena; a range in RAM is zeroed and gets its
    /// tables back from the copy the first round kept. Zeroing those tables
    /// too made two runs of one prompt differ from the first QSA layer on
    /// (`graph-native-route-r63` to `r72`).
    fn round_copies(&self, batch: &[Work], copies: &mut [(u64, u64, u64)]) -> Result<usize> {
        let mut n = 0usize;
        let mut push = |source: Option<u64>, to: u64, bytes: u64| -> Result<()> {
            let from = source.ok_or(Error::Invalid)?;
            *copies.get_mut(n).ok_or(Error::Capacity)? = (from, to, bytes);
            n += 1;
            Ok(())
        };
        let model = self.model();
        let uploading = !self.uploaded.get();
        if uploading {
            self.keep_tables()?;
            let image = model.image();
            for tensors in [&image.tensors, image.controls()] {
                for b in 0..tensors.banks() {
                    let bank = tensors.bank(b).map_err(|_| Error::Invalid)?;
                    let alias = tensors.alias(bank.alias).map_err(|_| Error::Invalid)?.va;
                    if bank.tier == 1 && in_vram(model, self.mappings, alias, bank.bytes) {
                        push(staging_address(model, self.mappings, alias, bank.bytes), alias, bank.bytes)?;
                    }
                }
            }
        }
        // A range in VRAM that this round uploads whole needs no copy of its
        // own; a range in RAM is reset in place at every Request's start,
        // a re-activation's first round among them.
        if batch.iter().any(|w| w.position == 0) {
            let slot = model.slot_schema(0)?;
            for r in 0..slot.ranges() {
                let range = slot.range(r).map_err(|_| Error::Invalid)?;
                if in_vram(model, self.mappings, range.canonical, range.bytes) {
                    if !uploading {
                        push(staging_address(model, self.mappings, range.canonical, range.bytes), range.canonical, range.bytes)?;
                    }
                } else {
                    self.reset_in_place(range.canonical, range.bytes)?;
                }
            }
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
            let buffer = unsafe { RamBuffer::allocate(2, total.max(1).next_multiple_of(4096), 4096) }
                .map_err(|_| Error::Capacity)?;
            let mut at = 0u64;
            self.slot_payload(|va, bytes| {
                let from = self.port(va, bytes)?;
                unsafe { core::ptr::copy_nonoverlapping(from, buffer.pointer().add(at as usize), bytes as usize) };
                at += bytes;
                Ok(())
            })?;
            *tables = Some(buffer);
        }
        Ok(())
    }
    /// Zero one of slot 0's ranges in RAM and put its captured tables back.
    fn reset_in_place(&self, va: u64, bytes: u64) -> Result<()> {
        let at = self.port(va, bytes)?;
        unsafe { core::ptr::write_bytes(at, 0, bytes as usize) };
        #[cfg(feature = "kernel")]
        {
            let filler = self.filler.ok_or(Error::State)?;
            let tables = unsafe { &*filler.tables.get() }.as_ref().ok_or(Error::State)?.pointer();
            let mut kept = 0u64;
            self.slot_payload(|span, n| {
                if span >= va && span + n <= va + bytes {
                    let to = self.port(span, n)?;
                    unsafe { core::ptr::copy_nonoverlapping(tables.add(kept as usize), to, n as usize) };
                }
                kept += n;
                Ok(())
            })?;
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    /// The `window` template with the fewest rows that holds `rows`.
    fn template_for(&self, rows: u32) -> Result<u32> {
        let graphs = &self.model().image().graphs;
        let mut best: Option<(u32, u32)> = None;
        for index in 0..graphs.count() {
            let template = graphs.get(index).map_err(|_| Error::Invalid)?;
            if template.kind() == 0
                && template.rows() >= rows
                && best.is_none_or(|(_, fewest)| template.rows() < fewest)
            {
                best = Some((index, template.rows()));
            }
        }
        best.map(|(index, _)| index).ok_or(Error::Capacity)
    }
    /// A bound slot's round: the captured `window` template for the round's
    /// rows, compiled through the one recorder and prepared on this slot's
    /// device under the key its one node names.
    fn prepare_template(&mut self, batch: &'a [Work], serial: u64, nodes: &mut [Node<'static>]) -> Result<usize> {
        if batch.is_empty() {
            return Err(Error::Invalid);
        }
        if self.program.is_some() {
            return Err(Error::State);
        }
        let _ = self.prepared.take();
        let rows = batch
            .iter()
            .try_fold(0u32, |n, w| n.checked_add(w.count))
            .ok_or(Error::Capacity)?;
        let refuse = |site: u64, code: u64| {
            note(b"ROLE_FLASH_ROUND prepare_error site=", &[(b"", site), (b" code=", code), (b" rows=", u64::from(rows))]);
        };
        let index = self.template_for(rows).inspect_err(|e| refuse(1, *e as u64))?;
        // The activation's upload, or a Request's pristine session: the
        // window's state ranges (GDN states, convolution and PLE histories,
        // K/V) are slot 0's, and the last Request left its own there.
        let mut copies = [(0u64, 0u64, 0u64); MAX_COPIES];
        let copied = self.round_copies(batch, &mut copies).inspect_err(|e| refuse(8, *e as u64))?;
        let uploading = !self.uploaded.get();
        // A decode round's token is the one the last round emitted: it joins
        // the Request's own sequence, where a later round's PLE rows read it
        // as a predecessor.
        for work in batch {
            let slot = self.slot(*work)?;
            if let Some(request) = self.requests[slot].as_mut() {
                let at = work.position as usize;
                if at >= request.count && at < MAX_PROMPT {
                    request.prompt[at] = work.token;
                }
            }
        }
        let span = u64::from(self.model().image().graphs.get(index).map_err(|_| Error::Invalid)?.rows());
        self.stage_inputs(batch, span).inspect_err(|e| refuse(7, *e as u64))?;
        let registry = self.registry.ok_or(Error::State).inspect_err(|e| refuse(2, *e as u64))?;
        let storage = self.storage.take().ok_or(Error::State).inspect_err(|e| refuse(3, *e as u64))?;
        let key = Key { program: u64::from(index) + 1, segment: 0, bindings: self.activation_id };
        let model = self.model();
        let program = model
            .compile_template(index, registry, storage, key, batch, self.mappings, &copies[..copied])
            .map_err(|e| {
                refuse(4, e as u64);
                Error::Invalid
            })?;
        let recording = program.recording();
        let submission = unsafe { program.owner_submission(self.mappings) }.inspect_err(|e| refuse(5, *e as u64))?;
        self.program = Some(program);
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
        note(b"ROLE_FLASH_ROUND prepared template=", &[(b"", u64::from(index)), (b" rows=", u64::from(rows)),
            (b" kernels=", recording.kernels as u64), (b" words=", recording.words as u64), (b" serial=", serial),
            (b" copies=", copied as u64)]);
        self.serial = serial;
        self.passes = 0;
        *nodes.first_mut().ok_or(Error::Capacity)? = Node {
            device: 0,
            op: Op::Gpu { program: key.program, segment: key.segment, bindings: key.bindings },
            after: &[],
        };
        // One CPU walk per window step, concurrent with the GPU Program and in
        // step order: it waits for the doorbell (`seq` reaches k + 1) and its
        // release raises `flag` to k + 1, which the step's wait kernel reads.
        let Some(_) = self.cpu.as_ref() else { return Ok(1) };
        let live = self.model().live();
        let template = self.model().image().graphs.get(index).map_err(|_| Error::Invalid)?;
        let steps = (0..template.waits())
            .filter(|&w| template.wait(w).is_ok_and(|w| w.flag == live.roles.flag.va))
            .count();
        if 1 + steps > nodes.len() || 1 + steps > PREDECESSORS.len() {
            return Err(Error::Capacity);
        }
        let seq = unsafe { &*self.port(live.roles.seq.va, 4)?.cast::<core::sync::atomic::AtomicU32>() };
        let flag = unsafe { &*self.port(live.roles.flag.va, 4)?.cast::<core::sync::atomic::AtomicU32>() };
        for k in 0..steps {
            let value = k as u32 + 1;
            let producer = unsafe { modelos_core::resources::Producer::after_prepare(seq, value) }?;
            let release = unsafe { modelos_core::resources::Release::after_prepare(flag, value) }?;
            nodes[1 + k] = Node {
                device: 1,
                op: Op::Cpu {
                    kernel: super::walk::WALK,
                    args: k as u64,
                    rows: modelos_core::resources::Rows { first: 0, count: rows },
                    producer,
                    release,
                },
                after: if k == 0 { &[] } else { &PREDECESSORS[1 + k] },
            };
        }
        Ok(1 + steps)
    }
    pub fn device_less(activation_id: u64, model: &'a Model<'a>) -> Self {
        Self {
            activation_id,
            model: Some(model),
            output: None,
            output_address: model.live().roles.out.va,
            device: None,
            requests: [const { None }; MAX_REQUESTS],
            longest_prompt: MAX_PROMPT,
            request_capacity: MAX_REQUESTS,
            prepared: None,
            stages: [Stage { layer: 0, program: 0, kind: super::Layer::Gdn }; MAX_STAGES],
            walks: [Expert::EMPTY; MAX_LAYERS],
            serial: 0,
            registry: None,
            storage: None,
            mappings: &[],
            program: None,
            passes: 0,
            uploaded: core::cell::Cell::new(false),
            cpu: None,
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
        let stages: &'a mut [Stage; MAX_STAGES] = unsafe { &mut *core::ptr::addr_of_mut!(self.stages) };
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
    pub fn binding(&'a mut self) -> Result<os_model::Binding<'a>> {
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
        let context = usize::try_from(self.model().image().description().context).unwrap_or(usize::MAX);
        self.longest_prompt = context.saturating_sub(1).min(MAX_PROMPT);
        // Every Request's rounds run on slot 0's state, so one is admitted at
        // a time until Requests are given slots of their own.
        let _ = live.plan.cap;
        self.request_capacity = 1;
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
    fn service(&mut self) -> Result<()> {
        match (self.filler, self.model) {
            (Some(filler), Some(model)) => unsafe { filler.serve(model) },
            _ => Ok(()),
        }
    }
    fn devices_mut(&mut self) -> (&mut GpuDevice<'a, 'a>, Option<&mut modelos_core::engine::worker::CpuDevice<'a, 1>>) {
        self.note_waiting();
        (
            self.device.as_mut().expect("a Flash slot's GpuDevice is bound at activation"),
            self.cpu.as_mut(),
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
    /// The format is the discriminator `Identity` does not carry: a native
    /// Image with these same numbers is a different model, so both are
    /// checked, and the identity is rebuilt from the Image this model parsed.
    fn validate_image(&self, image: &Image) -> Result<()> {
        if image.format() != modelos_core::image::ImageFormat::Graph {
            return Err(Error::Invalid);
        }
        let expected = Image::graph(&self.model().facts(), image.bounds().weights_device)?;
        if expected.identity() != image.identity() {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    fn reserve(&mut self, work: Work, prompt: &[u32], budget: u32) -> Result<()> {
        // The limits were read from the Image at `load`: its context is the
        // positions it declares, one of which the next token needs, which is
        // the same rule `Envelope::declared` applies to a native Image.
        // The array is the ceiling however the field was set: a limit larger
        // than the storage would let the copy below run past its end.
        if prompt.is_empty()
            || prompt.len() > self.longest_prompt.min(MAX_PROMPT)
            || budget == 0
        {
            return Err(Error::Invalid);
        }
        // The Plan declares the rows one round holds, which is the request
        // count its workspace was sized for.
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
        let mut copy = [0u32; MAX_PROMPT];
        copy[..prompt.len()].copy_from_slice(prompt);
        let slot = self
            .requests
            .iter_mut()
            .find(|request| request.is_none())
            .ok_or(Error::Capacity)?;
        *slot = Some(Request {
            work,
            prompt: copy,
            count: prompt.len(),
            budget,
        });
        Ok(())
    }
    /// The retained copy, never the scheduler's reusable buffer.
    fn prompt(&self, work: Work) -> Result<&[u32]> {
        let index = self.slot(work)?;
        let request = self.requests[index].as_ref().ok_or(Error::State)?;
        Ok(&request.prompt[..request.count])
    }
    fn release(&mut self, work: Work) -> Result<()> {
        let index = self.slot(work)?;
        self.requests[index] = None;
        Ok(())
    }
    /// Every row is one token of an admitted request. A Work covers `count`
    /// tokens from `position`, its first (a prompt may span fenced Steps, as
    /// Qwen's rounds read it), inside the Live port's own token count. One
    /// round runs one `window` template over its rows, so each Work is cut
    /// to the quantum and to the largest window, and the batch must fit it.
    /// A round takes up to the largest window's rows (see `normalize`).
    fn round_rows(&self) -> u32 {
        self.largest_window().unwrap_or(1)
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
        let window = self.largest_window()?;
        let rows = |work: &Work| -> Result<u32> {
            if work.count == 0 || work.position >= limit {
                return Err(Error::Invalid);
            }
            let request = self.requests[self.slot(*work)?].as_ref().ok_or(Error::State)?;
            let prompt = u32::try_from(request.count).map_err(|_| Error::Invalid)?;
            Ok(if work.position < prompt {
                quantum.min(prompt - work.position).min(window).min(limit - work.position)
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
        // A slot bound at activation runs the captured template; one with
        // no device (the host tests') still plans the stage list.
        if self.registry.is_some() {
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
    /// Drain the round, and when the caller publishes, read the tokens the
    /// graph left in the `out` role's cells.
    ///
    /// The cells are the OS's own retained coherent Object; `Readback`
    /// validates each against the vocabulary before the value is handed out,
    /// so a graph that wrote a token outside the Image's vocabulary is an
    /// error rather than a plausible number.
    fn retire(&mut self, step: &dyn DrainedStep, out: &mut [u32], publish: bool) -> Result<()> {
        if !step.is_drained() {
            return Err(Error::State);
        }
        // The drained round's Program gives its staging back for the next.
        if self.program.is_some() {
            if let Some(device) = self.device.as_mut() {
                device.clear_prepared()?;
            }
            self.storage = self.program.take().map(Compiled::into_storage);
            note(b"ROLE_FLASH_ROUND fenced serial=", &[(b"", self.serial)]);
        }
        if out.len() != step.batch().len() {
            return Err(Error::Invalid);
        }
        if !publish {
            return Ok(());
        }
        // A bound slot reads its window's tokens where the graph wrote them:
        // the `out` port, one int32 per row (the Verifier maps T * 4 + 16
        // bytes for it), in the bank mapped at its VA. The round's one Work
        // takes its last row's token.
        if self.registry.is_some() {
            let [work] = step.batch() else { return Err(Error::Capacity) };
            let rows = u64::from(work.count);
            let cells = self.port(self.output_address, rows * 4)?.cast::<i32>();
            let token = unsafe { cells.add(rows as usize - 1).read_volatile() };
            let vocab = self.model().image().description().vocab;
            // Every row's pick, and which rows' logits the head found
            // non-finite (the Verifier's `nf` blocks, 16 a row).
            let live = &self.model().live().roles;
            let blocks = live.nf.bytes / 4 / (live.tok.bytes / 4).max(1);
            let nf = self.port(live.nf.va, live.nf.bytes)?.cast::<u32>();
            let mut nonfinite = 0u64;
            let mut picks = 0u64;
            let mut picks_hi = 0u64;
            for t in 0..rows.min(8) {
                let pick = unsafe { cells.add(t as usize).read_volatile() } as u32;
                if t < 4 {
                    picks |= u64::from(pick & 0xffff) << (16 * t);
                } else {
                    picks_hi |= u64::from(pick & 0xffff) << (16 * (t - 4));
                }
            }
            for t in 0..rows.min(64) {
                if (0..blocks).any(|b| unsafe { nf.add((t * blocks + b) as usize).read_volatile() } != 0) {
                    nonfinite |= 1 << t;
                }
            }
            note(b"ROLE_FLASH_ROUND token=", &[(b"", token as u64), (b" rows=", rows), (b" serial=", self.serial),
                (b" picks=", picks), (b" picks_hi=", picks_hi), (b" nonfinite=", nonfinite), (b" blocks=", blocks)]);
            if let Some(filler) = self.filler {
                let f = filler.state();
                note(b"ROLE_FLASH_ROUND checks bad_x=", &[(b"", u64::from(f.bad_x)), (b" bad_y=", u64::from(f.bad_y)),
                    (b" reads=", f.reads), (b" refused=", u64::from(f.refused))]);
            }
            if token < 0 || token as u64 >= u64::from(vocab) {
                return Err(Error::Invalid);
            }
            *out.first_mut().ok_or(Error::Invalid)? = token as u32;
            return Ok(());
        }
        let readback = self.output.as_ref().ok_or(Error::State)?;
        let vocab = self.model().image().description().vocab;
        readback.validate(self.output_address, out.len(), vocab)?;
        readback.read_validated(self.output_address, out);
        Ok(())
    }
    /// Flash restores no prefix: its state is a running bank per slot, and
    /// the Image's prefix publication is the owner's, not the model's.
    unsafe fn restore(&self, _work: Work, _version: &Version, _step: &dyn ActivationStep) -> Result<()> {
        Ok(())
    }
    fn version(&self, work: Work) -> Result<Version> {
        let index = self.slot(work)?;
        let request = self.requests[index].as_ref().ok_or(Error::State)?;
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
        if self.program.is_some() || self.prepared.is_some() || self.requests.iter().any(Option::is_some) {
            return Err(Error::State);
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
        self.prepared.is_none() && self.program.is_none()
    }
}

#[cfg(test)]
#[path = "runtime_tests.rs"]
mod tests;