// SPDX-License-Identifier: MIT
//! Native body adapter for the existing composed-round controller. Sources,
//! Join, CPU Ops, recording storage and drainage stay on the same open Step.
use super::*;
use modelos_core::model::join::Target;
pub(super) struct NativeTail<'a> {
    pub(super) frame: Option<NativeMtpFrame<'a>>,
    pub(super) input: Option<NativeMtpInput<'a>>,
    pub(super) drafts: u32,
    pub(super) keep: u32,
    pub(super) caught: u32,
    pub(super) generated: u32,
    pub(super) known: bool,
    pub(super) lookup: Option<usize>,
    pub(super) started: u64,
}
impl<'a> FlashSlot<'a> {
    /// Record a native window body into the caller's existing open Step.
    /// Its completion exposes the retained head/Commit inputs; the MTP and
    /// accepted-prefix Commit tail must finish before the owner publishes.
    /// This entry does not select native serving or publish a Request frontier.
    ///
    /// # Safety
    /// The supplied frame belongs to this Model and exact admitted row map.
    /// Its charged Objects/CPU aliases/mappings are fenced and retained through
    /// this Step, including cancellation/recovery. All previous consumers drained.
    /// The owner has staged the selected bank version and restores it on abort;
    /// body completion alone neither commits nor rolls back its device writes.
    pub unsafe fn prepare_native_body(
        &mut self,
        frame: NativeWindowFrame<'a>,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        self.prepare_native_body_inner(frame, batch, serial, nodes, false)
    }
    pub(super) unsafe fn prepare_native_body_inner(
        &mut self,
        frame: NativeWindowFrame<'a>,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
        owned: bool,
    ) -> Result<usize> {
        self.prepare_native_body_grouped(frame, batch, serial, nodes, owned, None)
    }
    pub(super) unsafe fn prepare_native_body_grouped(
        &mut self,
        frame: NativeWindowFrame<'a>,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
        owned: bool,
        banked: Option<native_batch::NativeBatch>,
    ) -> Result<usize> {
        if nodes.is_empty()
            || self.program.is_some()
            || self.native.is_some()
            || self.round.is_some()
        {
            return Err(Error::State);
        }
        if !owned {
            self.native_untracked()?;
        }
        let work = if let Some(plan) = banked.as_ref() {
            plan.first().work
        } else {
            *batch
                .first()
                .filter(|_| batch.len() == 1)
                .ok_or(Error::Invalid)?
        };
        let request = self.slot(work)?;
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        // The engine publishes Work.token only when an output is emitted.
        // Known prompt rows, including their final sampled input, come from
        // this Request's retained immutable tokens throughout prefill.
        let token = if (work.position as usize) < r.count {
            r.prompt[work.position as usize]
        } else {
            work.token
        };
        if (!owned && frame.inputs().rows() != work.count)
            || frame.inputs().position() != work.position
            || frame.inputs().tokens().first().copied() != Some(token)
        {
            return Err(Error::Invalid);
        }
        if work.position != r.frontier || r.packet_cursor != 0 {
            return Err(Error::State);
        }
        let reset = banked
            .as_ref()
            .map_or(r.bank.is_none(), |p| p.first().reset);
        let bank = banked
            .as_ref()
            .map_or(r.bank.unwrap_or(0), |p| p.first().bank);
        if reset && r.frontier != 0 {
            return Err(Error::State);
        }
        self.state_bank(bank).ok_or(Error::State)?;
        self.resident.as_ref().ok_or(Error::State)?;
        let c = self.composition.as_ref().ok_or(Error::State)?;
        let operands = c.retain_mappings(
            self.mappings,
            self.pool_mappings.map_or(&[], |maps| maps.get()),
        )?;
        let previous = core::array::from_fn(|i| {
            work.position
                .checked_sub(2 - i as u32)
                .map_or(-1, |at| r.prompt[at as usize] as i32)
        });
        let inputs = if let Some(plan) = banked.as_ref() {
            frame
                .inputs()
                .prepare_ple_rows(self.model(), &plan.previous[..plan.rows as usize])?
        } else {
            frame.inputs().prepare_ple(self.model(), previous)?
        };
        let mut copies = [(0, 0, 0); MAX_COPIES];
        let copied = if reset && !owned {
            self.round_copies(None, &[0], &mut copies)?
        } else {
            0
        };
        let filler = self.filler.ok_or(Error::State)?;
        filler.open_round(false, false);
        let source =
            filler.prepare_prompt_inputs(self.model(), inputs.ple_rows, inputs.ple_output)?;
        self.native = Some(PromptRound {
            batch,
            banked,
            operands,
            request,
            bank,
            rows: frame.inputs().rows(),
            position: work.position,
            inputs: None,
            window: Some(frame),
            native_tail: None,
            owned,
            reset,
            copies,
            copied,
            reset_at: 0,
            phase: Phase::Inputs,
            layer: 0,
            shared_issued: false,
            summary: Summary {
                experts: 0,
                gpu_rows: 0,
                cpu_rows: 0,
            },
            on_cpu: [false; EXPERTS],
            group: 0,
            cpu: 0,
            members: [0; GROUP],
            misses: [0; GROUP],
            missing: 0,
            group_rows: None,
            source: Some(source),
            fill: None,
            ring: 0,
            next_missing: 0,
            transfer: None,
            staged: None,
            compute: None,
            sequence: 0,
            scan_first: 0,
            scan_quantized: false,
            mtp: 0,
            mtp_end: 0,
            first_needed: 0,
            draft: None,
            conversation_saves: [const { None }; MAX_REQUESTS],
            conversation_next: 0,
            after_save: None,
        });
        self.serial = serial;
        node(nodes, 1, source.op())?;
        Ok(1)
    }
    /// Continue a native window through Commit and the supplied MTP graph on
    /// the same open Step. The caller's between-Step table supplies drafts.
    /// Completion retains results but deliberately does not publish a Version
    /// or Request frontier: the state owner still supplies restore/publication.
    /// # Safety
    /// The body contract applies to every supplied frame. All charged storage,
    /// code and bank mappings remain held through Commit/MTP and cancellation.
    /// The selected bank is shadow state or recoverable from the owner's actual
    /// pre-body snapshot; an aborted Step may not reuse it before restoration.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare_native_window(
        &mut self,
        window: NativeWindowFrame<'a>,
        mtp: Option<NativeMtpFrame<'a>>,
        drafts: u32,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        self.prepare_native_window_inner(window, mtp, drafts, batch, serial, nodes, false)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn prepare_native_window_inner(
        &mut self,
        window: NativeWindowFrame<'a>,
        mtp: Option<NativeMtpFrame<'a>>,
        drafts: u32,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
        owned: bool,
    ) -> Result<usize> {
        let work = *batch
            .first()
            .filter(|_| batch.len() == 1)
            .ok_or(Error::Invalid)?;
        let r = self.requests[self.slot(work)?]
            .as_ref()
            .ok_or(Error::State)?;
        let known = (work.position as usize) < r.count;
        if drafts > MAX_WINDOW as u32
            || mtp.as_ref().is_none_or(|f| drafts > f.layout().outputs) && drafts != 0
            || known
                && (work.position as usize)
                    .checked_add(work.count as usize)
                    .is_none_or(|end| end > r.count)
        {
            return Err(Error::Invalid);
        }
        let n = self.prepare_native_body_inner(window, batch, serial, nodes, owned)?;
        self.native.as_mut().ok_or(Error::State)?.native_tail = Some(NativeTail {
            frame: mtp,
            input: None,
            drafts,
            keep: 0,
            caught: 0,
            generated: 0,
            known,
            lookup: None,
            started: now_ns(),
        });
        self.filler.ok_or(Error::State)?.open_round(true, !known);
        Ok(n)
    }
    pub(super) fn native_after_head(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let window = r.window.ok_or(Error::State)?;
        let tail = r.native_tail.as_mut().ok_or(Error::State)?;
        if tail.known {
            for (plane, name) in [
                &b"ROLE_GRAPH_HEAD residual"[..],
                &b"ROLE_GRAPH_HEAD mixed"[..],
                &b"ROLE_GRAPH_HEAD logits"[..],
            ]
            .into_iter()
            .enumerate()
            {
                let words = unsafe { window.head_words(plane) }?;
                for (part, words) in words.chunks_exact(4).enumerate() {
                    note(
                        name,
                        &[
                            (b"position", u64::from(r.position + r.rows - 1)),
                            (b"part", part as u64),
                            (b"a", u64::from(words[0])),
                            (b"b", u64::from(words[1])),
                            (b"c", u64::from(words[2])),
                            (b"d", u64::from(words[3])),
                        ],
                    );
                }
            }
        }
        if tail.known {
            for layer in 0..self.model().experts().layers() {
                let words = unsafe { window.head_words(3 + layer as usize) }?;
                note(
                    b"ROLE_GRAPH_HEAD layer_output",
                    &[
                        (b"position", u64::from(r.position + r.rows - 1)),
                        (b"layer", u64::from(layer)),
                        (b"a", u64::from(words[0])),
                        (b"b", u64::from(words[1])),
                        (b"c", u64::from(words[2])),
                        (b"d", u64::from(words[3])),
                    ],
                );
            }
            // Layer 0's probed buffers follow the per-layer outputs
            // (`NativeWindowFrame::probe`), up to the readback's last plane.
            let first = 3 + self.model().experts().layers() as usize;
            for probe in 0.. {
                let Ok(words) = (unsafe { window.head_words(first + probe) }) else {
                    break;
                };
                for (part, words) in words.chunks_exact(4).enumerate() {
                    note(
                        b"ROLE_GRAPH_HEAD layer0_probe",
                        &[
                            (b"position", u64::from(r.position + r.rows - 1)),
                            (b"probe", probe as u64),
                            (b"part", part as u64),
                            (b"a", u64::from(words[0])),
                            (b"b", u64::from(words[1])),
                            (b"c", u64::from(words[2])),
                            (b"d", u64::from(words[3])),
                        ],
                    );
                }
            }
        }
        tail.keep = if tail.known {
            r.rows
        } else {
            unsafe { window.greedy_keep(self.model().image().description().vocab) }?
        };
        if window.self_commits() {
            self.native_next_mtp(r, nodes)
        } else {
            r.phase = Phase::NativeCommit;
            self.prompt_program(r, 1 << S::COMMIT, &[], nodes)
        }
    }
    pub(super) fn native_next_mtp(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let window = r.window.ok_or(Error::State)?;
        let tail = r.native_tail.as_mut().ok_or(Error::State)?;
        let fronts = if tail.drafts == 0 {
            tail.keep
        } else {
            tail.keep - 1
        };
        if tail.frame.is_none() || tail.caught >= fronts && tail.generated >= tail.drafts {
            r.phase = Phase::NativeComplete;
            return Ok(RoundStage::COMPLETE);
        }
        let front = tail.caught < fronts;
        let row = if front { tail.caught } else { tail.keep - 1 };
        let mut frame = tail.frame.take().ok_or(Error::State)?;
        let (position, input) = if front || tail.generated == 0 {
            NativeMtpInput::from_target(&window, row)?
        } else {
            (
                r.position
                    .checked_add(tail.keep - 1)
                    .and_then(|p| p.checked_add(tail.generated))
                    .ok_or(Error::Capacity)?,
                frame.chain_input()?,
            )
        };
        // Work.token is admission metadata. The explicit GPU target/chain
        // token view is authoritative for the original embedding branch.
        let request = self.requests[r.request].as_ref().ok_or(Error::State)?;
        let next = r
            .position
            .checked_add(row)
            .and_then(|p| p.checked_add(1))
            .ok_or(Error::Capacity)?;
        let known_next =
            (tail.known && (front || tail.generated == 0) && (next as usize) < request.count)
                .then(|| request.prompt[next as usize]);
        let token = match known_next {
            Some(token) => token,
            None => unsafe { window.target_tokens(self.model().image().description().vocab) }?
                [row as usize],
        };
        let work = Work {
            position,
            token,
            count: 1,
            ..r.batch[0]
        };
        frame =
            unsafe { frame.advance(self.model(), work, if front { 0 } else { tail.generated }) }?;
        tail.input = Some(if known_next.is_some() {
            frame.seed_input(input.residual)?
        } else {
            input
        });
        tail.frame = Some(frame);
        r.phase = if front {
            Phase::NativeFront
        } else {
            Phase::NativeDraft
        };
        self.prompt_program(r, u32::MAX, &[], nodes)
    }
    /// Fenced operation completion only; no Version publication receipt.
    pub fn native_window_ready(&self) -> Option<(NativeWindowFrame<'a>, u32, u32)> {
        let r = self.native.as_ref()?;
        if r.phase != Phase::NativeComplete {
            return None;
        }
        let tail = r.native_tail.as_ref()?;
        Some((r.window?, tail.keep, tail.generated))
    }
    /// Borrow the retained draft frame only after all its producers drained.
    /// Its output accessor still requires the owner's actual Step fence.
    pub fn native_mtp_ready(&self) -> Option<&NativeMtpFrame<'a>> {
        let r = self.native.as_ref()?;
        if r.phase != Phase::NativeComplete {
            return None;
        }
        r.native_tail.as_ref()?.frame.as_ref()
    }
    /// Only after the last body/head Program's actual completion. These are
    /// still shadow-state views; this is no Commit or sampling receipt.
    pub fn native_body_ready(&self) -> Option<NativeWindowFrame<'a>> {
        let round = self.native.as_ref()?;
        (round.phase == Phase::BodyComplete)
            .then_some(round.window)
            .flatten()
    }
    pub(super) fn native_group(
        &mut self,
        round: &mut PromptRound<'a>,
        blobs: &[ExpertBlob<'a, 'a>],
        targets: &[Target],
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let window = round.window.ok_or(Error::State)?;
        let frame = window.layer(round.layer)?;
        let model = self.model();
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        // These are real fenced raw sources (resident, claimed RAM pool, or
        // the existing full-blob Scan stage). The writer grants no readiness.
        unsafe { frame.write_group(model, blobs) }?;
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        let groups = unsafe {
            crate::flash::native_moe::PublishedGroups::after_publication(
                model,
                round.layer,
                round.rows,
                round.rows.checked_mul(g.top_k).ok_or(Error::Capacity)?,
                blobs,
                frame.group_tables()?,
            )
        }
        .map_err(|_| Error::Invalid)?;
        // Unchanged portable GU entry and the source's ordinary sub16 down.
        // This is a declared original binding, not a measured variant selector.
        let work = frame.group_work(blobs.len() as u32, false, true)?;
        let ops = [ExpertOp::Native {
            groups: &groups,
            work,
            targets,
        }];
        let c = self.composition.as_ref().ok_or(Error::State)?;
        let plan = GroupPlan {
            layer: round.layer,
            table: c.host(HostBuffer::Bounds)?,
            routed: frame.host(NativeHost::Routed)?,
            slots: c.host(HostBuffer::Slots)?,
            ops: &ops,
            exchange: None,
            join: Some(unsafe { c.join_policy(round.layer, round.rows, self.serial) }?),
        };
        self.prompt_program(round, 1 << S::GROUPS, &[plan], nodes)
    }
}
