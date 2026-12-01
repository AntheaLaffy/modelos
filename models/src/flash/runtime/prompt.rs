// SPDX-License-Identifier: MIT
//! Prompt and window rounds on the owner's open Step. Only recording plans
//! live here: every GPU Program uses the OS composer, and a prompt chunk's
//! routing-dependent work is its worker's (`prompt_body`).
use super::*;
use crate::flash::{
    arch::segment as S,
    vocabulary::{ExpertOp, GroupPlan, MtpRows, Part},
    walk::prompt::GROUP,
};
use core::mem::MaybeUninit;
use modelos_core::{
    gpu::program::CoherentFlag, memory::state::transfer::MappedRange, model::RoundStage,
};
pub(crate) use prompt_body::PromptBody;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// A window's prelude, every layer, PLE and head in one Program, beside
    /// the walk.
    Body,
    BodyComplete,
    NativeCommit,
    NativeFront,
    NativeDraft,
    NativeComplete,
    NativeRestore,
    NativeSave,
    /// A prompt chunk's every layer in one Program, beside its worker.
    Prompt,
    Mtp,
    Done,
    NativeReset,
}

pub(super) struct PromptRound<'a> {
    batch: &'a [Work],
    banked: Option<native_batch::NativeBatch>,
    operands: &'a [&'a Mapping],
    request: usize,
    bank: usize,
    rows: u32,
    position: u32,
    inputs: Option<PromptInputs<'a>>,
    window: Option<NativeWindowFrame<'a>>,
    native_tail: Option<window::NativeTail<'a>>,
    owned: bool,
    reset: bool,
    copies: [(u64, u64, u64); MAX_COPIES],
    copied: usize,
    /// Next reset descriptor to record; readiness still comes from the Step.
    reset_at: usize,
    phase: Phase,
    layer: u32,
    /// The prompt body's worker and the pool's COPY channel it holds.
    body: Option<&'a PromptBody<'a>>,
    lease: Option<modelos_core::gpu::copy::Lease<'a>>,
    sequence: u32,
    /// The next chunk row the MTP phase drafts, the end of the current MTP
    /// Program, and Strata's `first_needed` for this prompt.
    mtp: u32,
    mtp_end: u32,
    first_needed: u64,
    /// Source E-9 batches in the activation's existing charged scratch.
    draft: Option<DraftRound<'a>>,
}
fn node(nodes: &mut [Node<'static>], device: usize, op: Op<'static>) -> Result<RoundStage> {
    *nodes.first_mut().ok_or(Error::Capacity)? = Node {
        device,
        op,
        gated: false,
    };
    Ok(RoundStage {
        nodes: 1,
        sealed: false,
    })
}
impl<'a> FlashSlot<'a> {
    /// Capability only; the owner's policy still chooses this Step's round.
    pub(super) fn composed_rows(&self) -> u32 {
        let Some(request) = self.requests.iter().flatten().next() else {
            return 0;
        };
        let mut work = request.work;
        work.position = request.frontier;
        work.count = 1;
        if self
            .composed_for(&[work], modelos_core::engine::policy::StepRound::Prefill)
            .unwrap_or(false)
        {
            self.composition.unwrap().layout().rows
        } else {
            0
        }
    }
    /// Compose initial or resumed prompt prefixes with known next tokens.
    /// A window supplies the final input's sampling.
    pub(super) fn composed_for(
        &self,
        batch: &[Work],
        round: modelos_core::engine::policy::StepRound,
    ) -> Result<bool> {
        if self.native.is_some()
            || self.round.is_some()
            || batch.len() != 1
            || self.requests.iter().flatten().count() != 1
            || round != modelos_core::engine::policy::StepRound::Prefill
            || self.composition.is_none()
            || self.resident.is_none()
            || self.cpu.is_none()
        {
            return Ok(false);
        }
        let Some(filler) = self.filler else {
            return Ok(false);
        };
        if self.model().image().graphs.count() != 0 && !self.model().composed_draft_declared()? {
            return Ok(false);
        }
        // Captured fallbacks keep their original group-sized pool. A native
        // Resident source is held by the normal Join/Source owner and needs
        // no RAM-tier slot. Misses still acquire their actual source there.
        if self.model().image().graphs.count() != 0
            && (filler.state().slots < GROUP as u32 || !filler.ready())
        {
            return Ok(false);
        }
        let work = batch[0];
        let r = self.requests[self.slot(work)?]
            .as_ref()
            .ok_or(Error::State)?;
        let bank = match r.bank {
            Some(bank) if self.uploaded.get() => bank,
            None if r.frontier == 0 => 0,
            _ => return Ok(false),
        };
        let Some(binding) = self.state_bank(bank) else {
            return Ok(false);
        };
        Ok(self.model().prompt_bank_supported(binding)?
            && r.packet_cursor == 0
            && work.position == r.frontier
            && work.count != 0
            && work.count <= self.composition.unwrap().layout().rows
            && (r.frontier as usize)
                .checked_add(work.count as usize)
                .is_some_and(|end| end < r.count))
    }
    pub(super) fn prepare_prompt(
        &mut self,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
        checkout: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<usize> {
        if nodes.is_empty()
            || self.program.is_some()
            || self.native.is_some()
            || self.round.is_some()
        {
            return Err(Error::State);
        }
        let work = *batch.first().ok_or(Error::Invalid)?;
        let request = self.slot(work)?;
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        let reset = r.bank.is_none();
        let bank = r.bank.unwrap_or(0);
        if reset && r.frontier != 0 {
            return Err(Error::State);
        }
        let owned = self.native_execution.is_some_and(|frame| {
            reset
                || frame
                    .saved_for(bank as u32)
                    .map(|s| s.version)
                    .or_else(|| frame.version(bank as u32))
                    .is_some_and(|v| v.position == u64::from(work.position))
        });
        if !owned {
            self.native_untracked()?;
        }
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        if !self
            .model()
            .prompt_bank_supported(self.state_bank(bank).ok_or(Error::State)?)?
        {
            return Err(Error::Invalid);
        }
        self.state_bank(bank).ok_or(Error::State)?;
        let end = work
            .position
            .checked_add(work.count)
            .ok_or(Error::Capacity)? as usize;
        if work.position != r.frontier || end >= r.count {
            return Err(Error::Invalid);
        }
        let c = self.composition.ok_or(Error::State)?;
        let operands = unsafe {
            c.retain_mappings(
                self.mappings,
                self.pool_mappings.map_or(&[], |maps| maps.get()),
            )
        }?;
        let inputs = unsafe {
            c.prompt_inputs(
                self.model(),
                &r.prompt[..r.count],
                work.position,
                work.count,
            )
        }?;
        if owned {
            self.history_inputs(request, bank, work.position)?;
        }
        let mut copies = [(0, 0, 0); MAX_COPIES];
        let copied = if reset && !owned {
            self.round_copies(None, &[0], &mut copies)?
        } else {
            0
        };
        self.filler.ok_or(Error::State)?.open_round(false, false, true);
        let ple = (inputs.ple_rows, inputs.ple_output);
        self.serial = serial;
        let round = PromptRound {
            batch,
            banked: None,
            operands,
            request,
            bank,
            rows: work.count,
            position: work.position,
            inputs: Some(inputs),
            window: None,
            native_tail: None,
            owned,
            reset,
            copies,
            copied,
            reset_at: 0,
            phase: Phase::Done,
            layer: 0,
            body: None,
            lease: None,
            sequence: 0,
            mtp: 0,
            mtp_end: 0,
            first_needed: 0,
            draft: None,
        };
        self.begin_round(round, ple, nodes, checkout)
    }
    /// Start the round's PLE rows and its first stage: the bank's state for
    /// an owned round, else its body. The walk (or the prompt worker) waits
    /// for the rows at layer 0, before its release lets layer 1 read them.
    fn begin_round(
        &mut self,
        mut r: PromptRound<'a>,
        (rows, out): (&[u32], *mut f32),
        nodes: &mut [Node<'static>],
        checkout: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<usize> {
        let filler = self.filler.ok_or(Error::State)?;
        unsafe { filler.start_prompt_inputs(self.model(), rows, out) }?;
        let stage = if r.owned {
            self.native_begin_state(&mut r, nodes)
        } else if r.window.is_some() {
            self.native_body(&mut r, nodes)
        } else {
            if r.reset {
                self.uploaded.set(true);
            }
            self.prompt_body(&mut r, nodes, checkout)
        };
        match stage {
            Ok(stage) => {
                self.native = Some(r);
                Ok(stage.nodes)
            }
            Err(error) => {
                if let Some(body) = r.body.take() {
                    unsafe { body.reclaim(&mut r.lease) }?;
                }
                self.reclaim_prompt_program()?;
                unsafe { filler.finish_prompt_inputs() }?;
                Err(error)
            }
        }
    }
    /// The chunk's next MTP Program: at most `MTP_ROWS` rows, whole groups,
    /// in Strata's group order; Done once every needed group has run.
    fn prompt_mtp(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        if let Some(draft) = r.draft.as_mut() {
            if let Some(batch) = draft.next() {
                r.mtp = batch.first;
                r.mtp_end = batch.first + batch.rows;
                r.phase = Phase::Mtp;
                return self.prompt_program(r, 1 << S::MTP, &[], nodes);
            }
            r.phase = Phase::Done;
            return Ok(RoundStage::COMPLETE);
        }
        if r.mtp >= r.rows {
            r.phase = Phase::Done;
            return Ok(RoundStage::COMPLETE);
        }
        let width = self.model().mtp_group_rows().max(1);
        let span = (MTP_ROWS / width).max(1) * width;
        r.mtp_end = r.mtp.saturating_add(span).min(r.rows);
        r.phase = Phase::Mtp;
        let stage = self.prompt_program(r, 1 << S::MTP, &[], nodes)?;
        r.mtp = r.mtp_end;
        Ok(stage)
    }
    /// Called only after the actual GPU prefix fenced (or whole Step drained).
    pub(in crate::flash::runtime) fn reclaim_prompt_program(&mut self) -> Result<()> {
        if self.program.is_some() {
            self.device.as_mut().ok_or(Error::State)?.clear_prepared()?;
            let pass = self.native.as_ref().and_then(|round| {
                self.native_execution?.layout().mtp?;
                match round.phase {
                    Phase::NativeFront => Some(0),
                    Phase::NativeDraft => Some(1),
                    _ => None,
                }
            });
            let program = self.program.take().unwrap();
            if let Some(pass) = pass {
                self.mtp_programs[pass] = Some(program);
            } else {
                self.storage = Some(program.into_storage());
            }
        }
        Ok(())
    }
    fn prompt_program(
        &mut self,
        round: &mut PromptRound<'a>,
        segments: u32,
        plans: &[GroupPlan<'_, 'a, 'a>],
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        round.sequence = round.sequence.checked_add(1).ok_or(Error::Capacity)?;
        let pass = self.native_execution.and_then(|frame| {
            frame.layout().mtp?;
            match round.phase {
                Phase::NativeFront => Some(0),
                Phase::NativeDraft => Some(1),
                _ => None,
            }
        });
        if self.program.is_none() {
            if let Some(pass) = pass {
                let bank = self.state_bank(round.bank).ok_or(Error::State)?;
                let initialize = self
                    .storage
                    .as_ref()
                    .ok_or(Error::State)?
                    .initialize_context;
                if let Some(program) = self.mtp_programs[pass].take() {
                    if program.bank.is_some_and(|bound| core::ptr::eq(bound, bank))
                        && program.storage.initialize_context == initialize
                    {
                        self.program = Some(program);
                    } else {
                        self.mtp_storage[pass] = Some(program.into_storage());
                    }
                }
            }
        }
        if self.program.is_some() {
            // MTP rebinds the existing recorded next-input COPY ports.
            let tail = round.native_tail.as_ref().ok_or(Error::State)?;
            let input = tail.input.ok_or(Error::State)?;
            unsafe {
                self.program
                    .as_mut()
                    .unwrap()
                    .rebind_mtp_inputs(input.token, input.residual)
            }
            .map_err(|_| Error::Invalid)?;
        } else {
            let c = self.composition.ok_or(Error::State)?;
            let key = Key {
                program: self.serial.max(1),
                segment: round.sequence,
                bindings: 0,
            };
            let bank = self.state_bank(round.bank).ok_or(Error::State)?;
            let registry = self.registry.ok_or(Error::State)?;
            let mut storage = if let Some(pass) = pass {
                match self.mtp_storage[pass].take() {
                    Some(mut storage) => {
                        storage.initialize_context = self
                            .storage
                            .as_ref()
                            .ok_or(Error::State)?
                            .initialize_context;
                        storage
                    }
                    None => unsafe {
                        self.native_execution
                            .ok_or(Error::State)?
                            .mtp_storage(pass, self.storage.as_ref().ok_or(Error::State)?)
                    }?,
                }
            } else {
                self.storage.take().ok_or(Error::State)?
            };
            let keep = Keep::snapshot(&mut storage);
            let compiled = if matches!(round.phase, Phase::NativeFront | Phase::NativeDraft) {
                (|| {
                    let tail = round
                        .native_tail
                        .as_ref()
                        .ok_or(modelos_core::gpu::Error::Invalid)?;
                    let frame = tail
                        .frame
                        .as_ref()
                        .ok_or(modelos_core::gpu::Error::Invalid)?;
                    let input = tail.input.ok_or(modelos_core::gpu::Error::Invalid)?;
                    // The advancing MTP row is recording input metadata. The
                    // enclosing Step retains its complete batch independently.
                    frame.compile(
                        self.model(),
                        input,
                        bank,
                        registry,
                        storage,
                        key,
                        round.batch,
                        if pass.is_some() {
                            self.mappings
                        } else {
                            round.operands
                        },
                        round.phase == Phase::NativeDraft,
                    )
                })()
            } else if let Some(window) = round.window {
                let first_bank = self.state_bank(round.bank).ok_or(Error::State)?;
                let mut group_table = [crate::flash::vocabulary::BankGroup {
                    bank: first_bank,
                    first: 0,
                    rows: 0,
                }; MAX_REQUESTS];
                let groups = if let Some(plan) = round.banked.as_ref() {
                    for (slot, group) in group_table
                        .iter_mut()
                        .zip(plan.groups[..plan.count].iter().flatten())
                    {
                        *slot = crate::flash::vocabulary::BankGroup {
                            bank: self.state_bank(group.bank).ok_or(Error::State)?,
                            first: group.first,
                            rows: group.rows,
                        };
                    }
                    Some(
                        crate::flash::vocabulary::BankGroups::new(
                            &group_table[..plan.count],
                            round.rows,
                        )
                        .map_err(|_| Error::Invalid)?,
                    )
                } else {
                    None
                };
                let compile = |parts: &[Option<Part<'_>>]| {
                    let banks = match groups {
                        Some(groups) => crate::flash::vocabulary::StateBanks::Groups(
                            if round.phase == Phase::NativeCommit {
                                groups.for_commit(window.layout().capacity)?
                            } else {
                                groups
                            },
                        ),
                        None => crate::flash::vocabulary::StateBanks::One(bank),
                    };
                    let copies = if segments & (1 << S::PRELUDE) != 0
                        || matches!(
                            round.phase,
                            Phase::NativeSave | Phase::NativeRestore | Phase::NativeReset
                        ) {
                        &round.copies[..round.copied]
                    } else {
                        &[]
                    };
                    self.model().compile_graph(
                        parts.iter().flatten(),
                        round.rows,
                        plans,
                        &[],
                        banks,
                        None,
                        registry,
                        storage,
                        key,
                        round.batch,
                        round.batch,
                        round.operands,
                        copies,
                        MtpRows::all(round.rows),
                    )
                };
                let inputs = |places| Part {
                    graph: window.inputs().graph(),
                    layers: 0..1,
                    segments,
                    arena: window.inputs().arena().address(),
                    places,
                };
                match round.phase {
                    Phase::NativeSave | Phase::NativeRestore | Phase::NativeReset => {
                        compile(&[Some(inputs(&window.places(c, Stage::Inputs)))])
                    }
                    Phase::NativeCommit => (|| {
                        let commit = |places| Part {
                            graph: window.commit(),
                            layers: 0..self.model().experts().layers(),
                            segments,
                            arena: window.inputs().arena().address(),
                            places,
                        };
                        if let (Some(plan), Some(groups)) = (round.banked.as_ref(), groups) {
                            let mut keeps = [0; MAX_REQUESTS];
                            for (n, g) in plan.groups[..plan.count].iter().flatten().enumerate() {
                                keeps[n] = g.rows;
                            }
                            let (places, _) = unsafe {
                                window.prepare_banked_commit(groups, &keeps[..plan.count], c)
                            }
                            .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                            return compile(&[Some(commit(&places))]);
                        }
                        let keep = round
                            .native_tail
                            .as_ref()
                            .ok_or(modelos_core::gpu::Error::Invalid)?
                            .keep;
                        let places = unsafe { window.prepare_commit(keep, c) }
                            .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                        compile(&[Some(commit(&places))])
                    })(),
                    // The body: the prelude, every layer, the PLE projection
                    // after layer 0 and the head, in one Program the walk
                    // runs beside.
                    _ => (|| {
                        let roles = self.model().live().roles;
                        let body = window.places(
                            c,
                            Stage::Body {
                                ids: (roles.ids.va, roles.ids.bytes),
                            },
                        );
                        let head = window.places(c, Stage::Head);
                        let prelude = window.places(c, Stage::Inputs);
                        let mut parts: [Option<Part<'_>>; 3 + crate::flash::walk::MAX_LAYERS] =
                            [const { None }; 3 + crate::flash::walk::MAX_LAYERS];
                        parts[0] = Some(Part {
                            graph: window.inputs().graph(),
                            layers: 0..1,
                            segments: 1 << S::PRELUDE,
                            arena: window.inputs().arena().address(),
                            places: &prelude,
                        });
                        let segments = segments & !(1 << S::PRELUDE);
                        let count = self.model().experts().layers() as usize;
                        if count > crate::flash::walk::MAX_LAYERS {
                            return Err(modelos_core::gpu::Error::Bounds);
                        }
                        for layer in 0..count as u32 {
                            let frame = window
                                .layer(layer)
                                .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                            let at = 1 + layer as usize + usize::from(layer > 0);
                            parts[at] = Some(Part {
                                graph: frame.graph(),
                                layers: layer..layer + 1,
                                segments,
                                arena: frame
                                    .arena()
                                    .map_err(|_| modelos_core::gpu::Error::Invalid)?
                                    .address(),
                                places: &body,
                            });
                        }
                        parts[2] = Some(Part {
                            graph: window.ple(),
                            layers: 1..2,
                            segments: 1 << S::ATTENTION,
                            arena: window.ple_arena().address(),
                            places: &head,
                        });
                        parts[count + 2] = Some(Part {
                            graph: window.head(),
                            layers: 0..1,
                            segments: 1 << S::HEAD,
                            arena: window.head_arena().address(),
                            places: &head,
                        });
                        compile(&parts)
                    })(),
                }
            } else if let Some(draft) = round.draft.as_ref() {
                let weights = self.model().prompt().weights();
                let tensor = |role| -> modelos_core::gpu::Result<MappedRange<'a>> {
                    let w = weights
                        .draft_tensor(role)
                        .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                    let count = u64::from(w.ne0) * u64::from(w.ne1);
                    let (address, bytes) = match w.kind {
                        0 => (w.data, count * 4),
                        30 => (w.data, count * 2),
                        8 => {
                            let b = (0..weights.blocks())
                                .map(|i| weights.block(i))
                                .find(|b| b.as_ref().is_ok_and(|b| b.kind == 8))
                                .ok_or(modelos_core::gpu::Error::Missing)?
                                .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                            if count % u64::from(b.elements) != 0 {
                                return Err(modelos_core::gpu::Error::Invalid);
                            }
                            (w.native, count / u64::from(b.elements) * u64::from(b.bytes))
                        }
                        _ => return Err(modelos_core::gpu::Error::Unsupported),
                    };
                    crate::flash::program::locate(round.operands, address, bytes)
                };
                // Planning and recording share the same failure cleanup: Keep
                // below restores the sole retained recording allocation.
                (|| {
                    let mut tensors = [tensor(0)?; 10];
                    for (i, t) in tensors.iter_mut().enumerate().skip(1) {
                        *t = tensor(i as u32)?;
                    }
                    let batch = unsafe {
                        draft.prepare(
                            crate::flash::mtp::Batch {
                                first: round.mtp,
                                rows: round.mtp_end - round.mtp,
                                position: round.position + round.mtp,
                            },
                            tensors,
                        )
                    }
                    .map_err(|_| modelos_core::gpu::Error::Invalid)?;
                    self.model().compile_graph(
                        &[Part {
                            graph: &batch.graph,
                            layers: 0..1,
                            segments: batch.segments,
                            arena: batch.arena.address(),
                            places: &batch,
                        }],
                        batch.work[0].count,
                        &[],
                        &[],
                        crate::flash::vocabulary::StateBanks::One(bank),
                        None,
                        registry,
                        storage,
                        key,
                        batch.work,
                        batch.work,
                        round.operands,
                        &[],
                        crate::flash::vocabulary::MtpRows::all(batch.work[0].count),
                    )
                })()
            } else {
                (|| {
                    let inputs = round
                        .inputs
                        .as_ref()
                        .ok_or(modelos_core::gpu::Error::Invalid)?;
                    // A prompt body is every layer, each its own part; the
                    // prelude rides in layer 0's.
                    let layers = if round.phase == Phase::Prompt {
                        0..self.model().experts().layers()
                    } else {
                        round.layer..round.layer + 1
                    };
                    let mut parts: [Option<Part<'_>>; crate::flash::walk::MAX_LAYERS] =
                        [const { None }; crate::flash::walk::MAX_LAYERS];
                    for layer in layers {
                        *parts
                            .get_mut(layer as usize)
                            .ok_or(modelos_core::gpu::Error::Bounds)? = Some(Part {
                            graph: &c.graph,
                            layers: layer..layer + 1,
                            segments: if round.phase == Phase::Prompt && layer != 0 {
                                segments & !(1 << S::PRELUDE)
                            } else {
                                segments
                            },
                            arena: c.arena.address(),
                            places: c,
                        });
                    }
                    self.model().compile_graph(
                        parts.iter().flatten(),
                        round.rows,
                        plans,
                        inputs.tokens,
                        crate::flash::vocabulary::StateBanks::One(bank),
                        Some(inputs.positions),
                        registry,
                        storage,
                        key,
                        round.batch,
                        round.batch,
                        round.operands,
                        if segments & (1 << S::PRELUDE) != 0
                            || matches!(
                                round.phase,
                                Phase::NativeSave | Phase::NativeRestore | Phase::NativeReset
                            )
                        {
                            &round.copies[..round.copied]
                        } else {
                            &[]
                        },
                        MtpRows {
                            first: round.mtp,
                            end: round.mtp_end,
                            first_needed: round.first_needed,
                        },
                    )
                })()
            };
            let compiled = match compiled {
                Ok(p) => p,
                Err(error) => {
                    note(
                        b"ROLE_GRAPH_COMPOSED compile_error serial=",
                        &[
                            (b"", self.serial),
                            (b" layer=", u64::from(round.layer)),
                            (b" segments=", u64::from(segments)),
                            (b" sequence=", u64::from(round.sequence)),
                            (b" cause=", error as u64),
                        ],
                    );
                    if let Some(pass) = pass {
                        self.mtp_storage[pass] = Some(unsafe { keep.restore() });
                    } else {
                        self.storage = Some(unsafe { keep.restore() });
                    }
                    return Err(Error::Invalid);
                }
            };
            self.program = Some(compiled);
        }
        let op = self.program.as_ref().ok_or(Error::State)?.op();
        let prepared = (|| {
            let submission = unsafe {
                self.program
                    .as_ref()
                    .unwrap()
                    .submission(round.operands)
            }
            .inspect_err(|error| {
                note(
                    b"ROLE_GRAPH_COMPOSED submission_error serial=",
                    &[
                        (b"", self.serial),
                        (b" layer=", u64::from(round.layer)),
                        (b" sequence=", u64::from(round.sequence)),
                        (b" code=", *error as u64),
                    ],
                );
            })
            .map_err(|_| Error::Invalid)?;
            self.device
                .as_mut()
                .ok_or(Error::State)?
                .prepare(submission)
        })();
        if let Err(error) = prepared {
            note(
                b"ROLE_GRAPH_COMPOSED prepare_error serial=",
                &[
                    (b"", self.serial),
                    (b" layer=", u64::from(round.layer)),
                    (b" sequence=", u64::from(round.sequence)),
                    (b" code=", error as u64),
                ],
            );
            let program = self.program.take().ok_or(Error::State)?;
            if let Some(pass) = pass {
                self.mtp_programs[pass] = Some(program);
            } else {
                self.storage = Some(program.into_storage());
            }
            return Err(error);
        }
        node(nodes, 0, op)
    }
    pub(super) fn continue_prompt(
        &mut self,
        nodes: &mut [Node<'static>],
        checkout: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<RoundStage> {
        let keep_mtp_program = self.native.as_ref().is_some_and(|round| {
            round.banked.is_none()
                && round
                    .native_tail
                    .as_ref()
                    .is_some_and(|tail| match round.phase {
                        Phase::NativeDraft => tail.generated + 1 < tail.drafts,
                        Phase::NativeFront => {
                            let fronts = tail.keep - u32::from(tail.drafts != 0);
                            tail.caught + 1 < fronts
                        }
                        _ => false,
                    })
        });
        if keep_mtp_program {
            // The previous GPU reader completed. MTP rebinds its COPY ports.
            self.device.as_mut().ok_or(Error::State)?.clear_prepared()?;
        } else {
            self.reclaim_prompt_program()?;
        }
        let mut r = self.native.take().ok_or(Error::State)?;
        let phase = r.phase;
        let result = (|| {
            match r.phase {
                Phase::NativeRestore => self.native_restored(&mut r, nodes),
                Phase::NativeReset => self.native_reset(&mut r, nodes),
                Phase::NativeSave => self.native_saved(&mut r, nodes, checkout),
                Phase::Body if r.banked.is_some() => {
                    r.phase = Phase::NativeCommit;
                    self.prompt_program(&mut r, 1 << S::COMMIT, &[], nodes)
                }
                Phase::Body if r.native_tail.is_some() => self.native_after_head(&mut r, nodes),
                Phase::Body => {
                    r.phase = Phase::BodyComplete;
                    Ok(RoundStage::COMPLETE)
                }
                Phase::NativeCommit if r.banked.is_some() => self.native_batch_front(&mut r, nodes),
                Phase::NativeCommit => self.native_next_mtp(&mut r, nodes),
                Phase::NativeFront if r.banked.is_some() => {
                    r.banked.as_mut().unwrap().front += 1;
                    self.native_batch_front(&mut r, nodes)
                }
                Phase::NativeFront => {
                    r.native_tail.as_mut().ok_or(Error::State)?.caught += 1;
                    self.native_next_mtp(&mut r, nodes)
                }
                Phase::NativeDraft => {
                    let tail = r.native_tail.as_mut().ok_or(Error::State)?;
                    unsafe {
                        tail.frame
                            .as_ref()
                            .ok_or(Error::State)?
                            .collect_output(tail.generated)?;
                    }
                    tail.generated += 1;
                    self.native_next_mtp(&mut r, nodes)
                }
                Phase::BodyComplete | Phase::NativeComplete => Ok(RoundStage::COMPLETE),
                Phase::Prompt => {
                    // The worker's Op completed.
                    if let Some(body) = r.body.take() {
                        unsafe { body.reclaim(&mut r.lease) }?;
                    }
                    // The draft's prompt rows read the last layer's output.
                    r.layer = self.model().experts().layers() - 1;
                    {
                        if self.model().image().graphs.count() == 0
                            && !self.model().composed_draft_declared()?
                        {
                            r.phase = Phase::Done;
                            return Ok(RoundStage::COMPLETE);
                        }
                        // Strata's MtpDrafter::prefill: cells at or before
                        // prompt_len - window - 64 never enter the drafter's
                        // window again, and their groups are skipped.
                        let window = self.model().draft_window_cells()?;
                        let prompt =
                            self.requests[r.request].as_ref().ok_or(Error::State)?.count as u64;
                        r.first_needed = if window > 0 && prompt > 0 {
                            prompt.saturating_sub(window.saturating_add(64))
                        } else {
                            0
                        };
                        if let Some(options) = self.model().prompt().weights().draft_options() {
                            let raw = self.model().state()?;
                            let pool = crate::flash::state::draft_pool(raw)?;
                            // The current append recipe binds the resident Q8
                            // pool. Streamed rings need the original host mirror
                            // operands and continue to use the captured fallback.
                            if pool.physical_slots >= pool.logical_pages {
                                let c = self.composition.ok_or(Error::State)?;
                                match unsafe {
                                    c.draft_round(
                                        self.model(),
                                        r.batch[0],
                                        r.first_needed,
                                        options,
                                        None,
                                    )
                                } {
                                    Ok(Some(draft)) => r.draft = Some(draft),
                                    Ok(None) => {
                                        r.phase = Phase::Done;
                                        return Ok(RoundStage::COMPLETE);
                                    }
                                    Err(Error::Capacity) => {} // source's small-region fallback
                                    Err(error) => return Err(error),
                                }
                            }
                        }
                        let width = u64::from(self.model().mtp_group_rows().max(1));
                        let before = r.first_needed.saturating_sub(u64::from(r.position));
                        let skipped = if before >= width {
                            ((before - width) / width + 1) * width
                        } else {
                            0
                        };
                        r.mtp = u32::try_from(skipped).unwrap_or(u32::MAX).min(r.rows);
                        self.prompt_mtp(&mut r, nodes)
                    }
                }
                Phase::Mtp => self.prompt_mtp(&mut r, nodes),
                Phase::Done => Ok(RoundStage::COMPLETE),
            }
        })();
        if let Err(error) = result {
            note(
                b"ROLE_GRAPH_COMPOSED continue_error serial=",
                &[
                    (b"", self.serial),
                    (b" phase=", phase as u64),
                    (b" layer=", u64::from(r.layer)),
                    (b" code=", error as u64),
                ],
            );
        }
        self.native = Some(r);
        result
    }
    pub(super) fn retire_prompt(&mut self, proof: CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        let publish = proof.succeeded();
        self.reclaim_prompt_program()?;
        let r = self.native.as_mut().ok_or(Error::State)?;
        // Abort uses the same Step drain as success. Only now may the COPY
        // channel be returned, even when compute failed first.
        if let Some(body) = r.body.take() {
            unsafe { body.reclaim(&mut r.lease) }?;
        }
        unsafe { self.filler.ok_or(Error::State)?.finish_prompt_inputs() }?;
        if publish && r.owned && r.banked.is_some() {
            self.publish_native_batch(out)?;
        } else if publish && r.owned {
            let tokens = if let Some(window) = r.window {
                let keep = r.native_tail.as_ref().ok_or(Error::State)?.keep;
                &window.inputs().tokens()[..keep as usize]
            } else {
                r.inputs.as_ref().ok_or(Error::State)?.tokens
            };
            native_state::publish(
                r,
                self.requests[r.request].as_mut().ok_or(Error::State)?,
                self.native_execution.ok_or(Error::State)?,
                self.model.ok_or(Error::State)?.image().description().vocab,
                out,
            )?;
            if let Some(frame) = self.native_execution {
                frame.history().append(r.bank as u32, tokens);
            }
            if let Some(tail) = r.native_tail.as_ref().filter(|t| !t.known) {
                self.draft_outcome = Some(modelos_core::engine::policy::DraftOutcome {
                    flags: u32::from(tail.lookup.is_some()),
                    rows: r.rows,
                    accepted: tail.keep - 1,
                    matched: tail.lookup.unwrap_or(0) as u32,
                    ms: now_ns().saturating_sub(tail.started) as f64 / 1e6,
                });
                self.alone_windows += 1;
            }
        } else if publish {
            let request = self.requests[r.request].as_mut().ok_or(Error::State)?;
            let end = r.position.checked_add(r.rows).ok_or(Error::Capacity)?;
            request.bank = Some(r.bank);
            request.frontier = end;
            request.draft_count = 0;
            request.drafts_at = end;
            out[0] = request.prompt[end as usize];
        }
        let r = self.native.as_ref().ok_or(Error::State)?;
        let decode = r.banked.as_ref().map_or_else(
            || r.native_tail.as_ref().is_some_and(|t| !t.known),
            |p| p.groups[..p.count].iter().flatten().any(|g| !g.known),
        );
        self.native = None;
        if let Some(filler) = self.filler {
            unsafe { filler.grow() };
            filler.land_swaps(decode);
        }
        Ok(())
    }
}



#[path = "prompt_body.rs"]
mod prompt_body;

#[path = "window.rs"]
mod window;

#[path = "native_batch.rs"]
pub(super) mod native_batch;
#[path = "native_state.rs"]
mod native_state;
