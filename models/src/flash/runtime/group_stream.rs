// SPDX-License-Identifier: MIT
//! Routed native groups reuse the Scan ring and its fenced source lifetime.
use super::*;
use crate::flash::expert::ScanBatch;
use modelos_core::model::join::Target;

impl<'a> FlashSlot<'a> {
    pub(super) fn native_group_stage(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        if round.missing == 0 {
            return self.native_group_after_stage(round, nodes);
        }
        let model = self.model();
        let c = self.composition.as_ref().ok_or(Error::State)?;
        let filler = self.filler.ok_or(Error::State)?;
        let fill = round.fill.ok_or(Error::State)?;
        let ring = c.device(DeviceBuffer::StreamRing)?;
        let bytes = model
            .experts()
            .format(round.layer)
            .map_err(|_| Error::Invalid)?
            .bytes;
        let mut sources: [MaybeUninit<ExpertBlob<'a, 'a>>; GROUP] =
            [const { MaybeUninit::uninit() }; GROUP];
        for (i, out) in sources[..round.missing].iter_mut().enumerate() {
            out.write(unsafe { filler.prompt_blob(model, fill, i, round.operands) }?.weights);
        }
        let sources = unsafe {
            core::slice::from_raw_parts(
                sources.as_ptr().cast::<ExpertBlob<'a, 'a>>(),
                round.missing,
            )
        };
        let mut ops: [MaybeUninit<ExpertOp<'_, 'a, 'a>>; GROUP] =
            [const { MaybeUninit::uninit() }; GROUP];
        for (i, source) in sources.iter().enumerate() {
            // A one-expert Scan interval keeps the original copy builder's
            // identity checks while routed group IDs need not be contiguous.
            ops[i].write(ExpertOp::ScanStage(ScanBatch {
                layer: round.layer,
                first: source.expert(),
                sources: core::slice::from_ref(source),
                ring: view(ring, i as u64 * bytes, bytes)?,
            }));
        }
        let ops = unsafe {
            core::slice::from_raw_parts(ops.as_ptr().cast::<ExpertOp<'_, 'a, 'a>>(), round.missing)
        };
        let window = round.window.ok_or(Error::State)?;
        let plan = GroupPlan {
            layer: round.layer,
            table: c.host(HostBuffer::Bounds)?,
            routed: window.layer(round.layer)?.host(NativeHost::Routed)?,
            slots: c.host(HostBuffer::Slots)?,
            ops,
            exchange: None,
            join: Some(unsafe { c.join_policy(round.layer, round.rows, self.serial) }?),
        };
        round.phase = Phase::GroupStage;
        self.prompt_program(round, 1 << S::GROUPS, &[plan], nodes)
    }

    fn next_native_source(&mut self, round: &PromptRound<'a>) -> Result<Option<PromptSource>> {
        let model = self.model();
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let c = self.composition.as_mut().ok_or(Error::State)?;
        let policy = unsafe { c.join_policy(round.layer, round.rows, self.serial) }?;
        let (_, tables) = unsafe { c.routing(round.rows, g.top_k, g.experts) }?;
        let mut misses = [0; GROUP];
        let mut missing = 0;
        if round.group + 1 < round.summary.groups() {
            let next = round.summary.group(&tables, round.group + 1)?;
            for &expert in &tables.order[next.first..next.first + next.experts] {
                match policy.table.target(expert)? {
                    Target::Probe => {
                        misses[missing] = expert;
                        missing += 1;
                    }
                    Target::Resident => {}
                    Target::Cpu => return Err(Error::State),
                }
            }
        } else if let Some(expert) =
            (round.cpu..g.experts as usize).find(|&e| round.on_cpu[e] && tables.counts[e] != 0)
        {
            // The same frozen CPU order prompt_next consumes after GPU groups.
            misses[0] = expert as u32;
            missing = 1;
        } else {
            return Ok(None);
        }
        Ok(Some(unsafe {
            self.filler.ok_or(Error::State)?.prepare_prompt_source(
                model,
                round.layer,
                &misses[..missing],
                round.rows,
            )
        }?))
    }

    pub(super) fn native_group_after_stage(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        // The copy Program drained, or this group has no RAM source at all.
        // Current compute reads only retained VRAM; RAM may fill the next group.
        unsafe {
            self.filler
                .ok_or(Error::State)?
                .end_prompt(round.fill.ok_or(Error::State)?)
        }?;
        round.fill = None;
        let model = self.model();
        let c = self.composition.as_ref().ok_or(Error::State)?;
        let ring = c.device(DeviceBuffer::StreamRing)?;
        let bytes = model
            .experts()
            .format(round.layer)
            .map_err(|_| Error::Invalid)?
            .bytes;
        let rows = round.group_rows.ok_or(Error::State)?;
        let policy = unsafe { c.join_policy(round.layer, round.rows, self.serial) }?;
        let mut blobs: [MaybeUninit<ExpertBlob<'a, 'a>>; GROUP] =
            [const { MaybeUninit::uninit() }; GROUP];
        let mut targets = [Target::Resident; GROUP];
        for (i, &expert) in round.members[..rows.experts].iter().enumerate() {
            targets[i] = policy.table.target(expert)?;
            let blob = match targets[i] {
                Target::Resident => unsafe {
                    self.resident
                        .as_ref()
                        .ok_or(Error::State)?
                        .blob(round.layer, expert)
                }?
                .ok_or(Error::State)?,
                Target::Probe => {
                    let at = round.misses[..round.missing]
                        .iter()
                        .position(|&e| e == expert)
                        .ok_or(Error::State)?;
                    unsafe {
                        ExpertBlob::after_transfer(
                            model,
                            round.layer,
                            expert,
                            view(ring, at as u64 * bytes, bytes)?,
                        )
                    }
                    .map_err(|_| Error::Invalid)?
                }
                Target::Cpu => return Err(Error::State),
            };
            blobs[i].write(blob);
        }
        let blobs = unsafe {
            core::slice::from_raw_parts(blobs.as_ptr().cast::<ExpertBlob<'a, 'a>>(), rows.experts)
        };
        round.source = self.next_native_source(round)?;
        if round.source.is_some() && nodes.len() < 2 {
            return Err(Error::Capacity);
        }
        round.phase = Phase::GroupGpu;
        let mut stage = self.native_group(round, blobs, &targets[..rows.experts], nodes)?;
        if let Some(source) = round.source {
            node(&mut nodes[1..], 1, source.op())?;
            stage.nodes = 2;
        }
        Ok(stage)
    }
}
