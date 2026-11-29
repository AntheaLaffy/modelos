// SPDX-License-Identifier: MIT
//! Routed native groups reuse the Scan ring and its fenced source lifetime.
use super::*;
use crate::flash::expert::ScanBatch;
use modelos_core::model::join::Target;

impl<'a> FlashSlot<'a> {
    fn copy_target(&self, round: &PromptRound<'a>) -> Option<(usize, usize)> {
        round.source?;
        let experts = self.model().experts().experts();
        let (ring, count) = match round.phase {
            Phase::GroupSource if round.window.is_some() => (round.ring, round.missing),
            Phase::GroupGpu
                if round.window.is_some() && round.group + 1 < round.summary.groups() =>
            {
                (round.ring ^ 1, round.next_missing)
            }
            Phase::ScanSource => (
                round.ring,
                (experts - round.scan_first).min(GROUP as u32) as usize,
            ),
            Phase::ScanCompute if round.scan_first + (GROUP as u32) < experts => (
                round.ring ^ 1,
                (experts - round.scan_first - GROUP as u32).min(GROUP as u32) as usize,
            ),
            _ => return None,
        };
        (count != 0).then_some((ring, count))
    }

    /// Service emits a real node only after the owner collected this exact
    /// source Op. The source's mailbox state is not the completion proof.
    pub(super) fn service_transfer(
        &mut self,
        round: &mut PromptRound<'a>,
        step: &dyn os_model::RoundStep,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        if round.transfer.is_some() || nodes.is_empty() {
            return Ok(0);
        }
        let Some((ring, count)) = self.copy_target(round) else {
            return Ok(0);
        };
        let source = round.source.ok_or(Error::State)?;
        let Op::Cpu {
            kernel, args, rows, ..
        } = source.op()
        else {
            return Err(Error::State);
        };
        let collected = step.node_range().any(|i| {
            step.completed_node(i as u16).is_ok_and(|node| {
                node.device == 1
                    && matches!(node.op, Op::Cpu { kernel: k, args: a, rows: r, .. }
                    if k == kernel && a == args && r == rows)
            })
        });
        if !collected {
            return Ok(0);
        }
        let model = self.model();
        let filler = self.filler.ok_or(Error::State)?;
        let fill = unsafe { filler.claim_prompt_source(source) }?;
        round.source = None;
        round.fill = Some(fill);
        let c = self.composition.as_ref().ok_or(Error::State)?;
        let mut inputs: [MaybeUninit<MappedRange<'a>>; GROUP] =
            [const { MaybeUninit::uninit() }; GROUP];
        let mut bytes = 0u64;
        // This request is exactly this group's (or its prefetch's) misses,
        // so its own entry order is that order.
        for (i, out) in inputs[..count].iter_mut().enumerate() {
            let data = unsafe { filler.prompt_blob(model, fill, i, round.operands) }?
                .weights
                .data();
            bytes = bytes.checked_add(data.bytes()).ok_or(Error::Capacity)?;
            out.write(data);
        }
        let inputs = unsafe {
            core::slice::from_raw_parts(inputs.as_ptr().cast::<MappedRange<'a>>(), count)
        };
        round.sequence = round.sequence.checked_add(1).ok_or(Error::Capacity)?;
        let key = Key {
            program: self.serial.max(1),
            segment: round.sequence,
            bindings: self.activation_id,
        };
        let op = unsafe {
            c.prepare_copy(
                self.device.as_mut().ok_or(Error::State)?,
                inputs,
                view(c.stream_ring(ring)?, 0, bytes)?,
                round.operands,
                key,
                1,
            )
        }?;
        node(nodes, 0, op)?;
        round.transfer = Some(Transfer { ring, count });
        Ok(1)
    }

    /// Called only by the existing fully fenced prefix continuation. An issued
    /// copy alone never makes its destination a compute input.
    pub(super) fn finish_transfer(&mut self, round: &mut PromptRound<'a>) -> Result<bool> {
        let Some(transfer) = round.transfer else {
            return Ok(self.copy_target(round).is_none());
        };
        self.device.as_mut().ok_or(Error::State)?.clear_copy()?;
        unsafe {
            self.filler
                .ok_or(Error::State)?
                .end_prompt(round.fill.ok_or(Error::State)?)
        }?;
        round.fill = None;
        round.transfer = None;
        round.ring = transfer.ring;
        round.staged = Some(transfer.count);
        Ok(true)
    }

    pub(super) fn native_group_stage(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        if round.staged.is_some() || round.missing == 0 {
            return self.native_group_after_stage(round, nodes);
        }
        let model = self.model();
        let c = self.composition.as_ref().ok_or(Error::State)?;
        let filler = self.filler.ok_or(Error::State)?;
        let fill = round.fill.ok_or(Error::State)?;
        let ring = c.stream_ring(round.ring)?;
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
            join: Some(self.layer_policy(round)?),
        };
        round.phase = Phase::GroupStage;
        self.prompt_program(round, 1 << S::GROUPS, &[plan], nodes)
    }

    fn next_native_source(
        &mut self,
        round: &PromptRound<'a>,
    ) -> Result<Option<(PromptSource, usize)>> {
        let model = self.model();
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let mut misses = [0; EXPERTS];
        let mut missing = 0;
        if round.group + 1 < round.summary.groups() {
            let policy = self.layer_policy(round)?;
            let c = self.composition.as_mut().ok_or(Error::State)?;
            let (_, tables) = unsafe { c.routing(round.rows, g.top_k, g.experts) }?;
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
        } else {
            // The layer's whole CPU share, the one request prompt_next
            // claims after the GPU groups: its fill overlaps this group.
            (misses, missing) = self.cpu_share(round)?;
            if missing == 0 {
                return Ok(None);
            }
        }
        Ok(Some((
            unsafe {
                self.filler.ok_or(Error::State)?.prepare_prompt_source(
                    model,
                    round.layer,
                    &misses[..missing],
                    round.rows,
                )
            }?,
            missing,
        )))
    }

    pub(super) fn native_group_after_stage(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        // The copy Program drained, or this group has no RAM source at all.
        // Current compute reads only retained VRAM; RAM may fill the next group.
        if let Some(count) = round.staged.take() {
            if count != round.missing {
                return Err(Error::State);
            }
        } else if round.window.is_some() {
            unsafe {
                self.filler
                    .ok_or(Error::State)?
                    .end_prompt(round.fill.ok_or(Error::State)?)
            }?;
            round.fill = None;
        }
        let model = self.model();
        let c = self.composition.as_ref().ok_or(Error::State)?;
        let ring = c.stream_ring(round.ring)?;
        let bytes = model
            .experts()
            .format(round.layer)
            .map_err(|_| Error::Invalid)?
            .bytes;
        let rows = round.group_rows.ok_or(Error::State)?;
        let policy = self.layer_policy(round)?;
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
        // A resident layer's fill already holds every group's misses, so
        // there is no next source to prefetch; a streaming layer prefetches.
        let next = if round.window.is_some() {
            self.next_native_source(round)?
        } else {
            None
        };
        round.source = next.map(|(source, _)| source);
        round.next_missing = next.map_or(0, |(_, count)| count);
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
