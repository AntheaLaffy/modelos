// SPDX-License-Identifier: MIT
//! Native body adapter for the existing composed-round controller. Sources,
//! Join, CPU Ops, recording storage and drainage stay on the same open Step.
use super::*;
use modelos_core::model::join::Target;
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
        if nodes.is_empty()
            || self.program.is_some()
            || self.native.is_some()
            || self.round.is_some()
        {
            return Err(Error::State);
        }
        let work = *batch
            .first()
            .filter(|_| batch.len() == 1)
            .ok_or(Error::Invalid)?;
        if frame.inputs().rows() != work.count
            || frame.inputs().position() != work.position
            || frame.inputs().tokens().first().copied() != Some(work.token)
        {
            return Err(Error::Invalid);
        }
        let request = self.slot(work)?;
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        if work.position != r.frontier || r.packet_cursor != 0 {
            return Err(Error::State);
        }
        let reset = r.bank.is_none();
        let bank = r.bank.unwrap_or(0);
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
        let inputs = frame.inputs().prepare_ple(self.model(), previous)?;
        let mut copies = [(0, 0, 0); MAX_COPIES];
        let copied = if reset {
            self.round_copies(None, None, &[0], &mut copies)?
        } else {
            0
        };
        let filler = self.filler.ok_or(Error::State)?;
        filler.open_round(false, false);
        let source =
            filler.prepare_prompt_inputs(self.model(), inputs.ple_rows, inputs.ple_output)?;
        self.native = Some(PromptRound {
            batch,
            operands,
            request,
            bank,
            rows: work.count,
            position: work.position,
            inputs: None,
            window: Some(frame),
            reset,
            copies,
            copied,
            phase: Phase::Inputs,
            layer: 0,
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
            compute: None,
            sequence: 0,
            scan_first: 0,
            scan_quantized: false,
            mtp: 0,
            mtp_end: 0,
            first_needed: 0,
            draft: None,
        });
        self.serial = serial;
        node(nodes, 1, source.op())?;
        Ok(1)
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
