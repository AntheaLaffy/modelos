// SPDX-License-Identifier: MIT
//! Routed native groups reuse the Scan ring and its fenced source lifetime.
use super::*;
use modelos_core::model::join::Target;

impl<'a> FlashSlot<'a> {
    fn copy_ring(&self, round: &PromptRound<'a>) -> Result<Option<usize>> {
        if round.source.is_none() {
            return Ok(None);
        }
        Ok(match round.phase {
            Phase::GroupSource | Phase::ScanSource => Some(round.ring),
            Phase::GroupGpu
                if round.window.is_some() && round.group + 1 < self.route_sources()?.summary.groups() =>
            {
                Some(round.ring ^ 1)
            }
            Phase::ScanCompute
                if round.scan_first + (GROUP as u32) < self.model().experts().experts() =>
            {
                Some(round.ring ^ 1)
            }
            _ => None,
        })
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
        let Some(ring) = self.copy_ring(round)? else {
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
        let filler = self.filler.ok_or(Error::State)?;
        let fill = unsafe { filler.claim_prompt_source(source) }?;
        round.source = None;
        round.fill = Some(fill);
        let exact_group = round.phase == Phase::GroupSource;
        let count = if exact_group {
            self.group_sources(round.group)?.len()
        } else {
            fill.count()
        };
        let stage = self.prepare_transfer(round, ring, count, exact_group, nodes)?;
        Ok(stage.nodes)
    }

    pub(super) fn prepare_transfer(
        &mut self,
        round: &mut PromptRound<'a>,
        ring: usize,
        count: usize,
        exact_group: bool,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let model = self.model();
        let filler = self.filler.ok_or(Error::State)?;
        let fill = round.fill.ok_or(Error::State)?;
        let c = self.composition.ok_or(Error::State)?;
        let mut inputs: [MaybeUninit<MappedRange<'a>>; GROUP] =
            [const { MaybeUninit::uninit() }; GROUP];
        let mut bytes = 0u64;
        for (i, out) in inputs[..count].iter_mut().enumerate() {
            let blob = if exact_group {
                unsafe {
                    filler.prompt_blob_of(
                        model, fill, self.group_sources(round.group)?[i], round.operands,
                    )
                }?
            } else {
                // Scan and streaming prefetch requests are already ordered as
                // the exact interval they stage.
                unsafe { filler.prompt_blob(model, fill, i, round.operands) }?
            };
            let data = blob.weights.data();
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
        round.transfer = Some(Transfer { ring });
        node(nodes, 0, op)
    }

    /// Collect a COPY at its fenced prefix before admitting its consumers.
    pub(super) fn finish_transfer(&mut self, round: &mut PromptRound<'a>) -> Result<bool> {
        let Some(transfer) = round.transfer else {
            // Scan can stage directly from its already-fenced source Op.
            return Ok(matches!(round.phase, Phase::ScanSource | Phase::ScanCompute)
                || self.copy_ring(round)?.is_none());
        };
        self.device.as_mut().ok_or(Error::State)?.clear_copy()?;
        // Composed groups retain their shared layer fill until final compute.
        // Streaming and scan release each fill at its actual COPY fence.
        if round.window.is_some() || round.phase != Phase::GroupSource {
            unsafe {
                self.filler
                    .ok_or(Error::State)?
                    .end_prompt(round.fill.ok_or(Error::State)?)
            }?;
            round.fill = None;
        }
        round.transfer = None;
        round.ring = transfer.ring;
        round.staged = true;
        Ok(true)
    }

    fn next_native_source(
        &mut self,
        round: &PromptRound<'a>,
    ) -> Result<Option<PromptSource>> {
        let sources = if round.group + 1 < self.route_sources()?.summary.groups() {
            self.group_sources(round.group + 1)?
        } else {
            self.cpu_share(round)?
        };
        if sources.is_empty() {
            return Ok(None);
        }
        Ok(Some(unsafe {
            self.filler.ok_or(Error::State)?.prepare_prompt_source(
                self.model(), round.layer, sources, round.rows,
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
        if !core::mem::take(&mut round.staged) && round.window.is_some() {
            if let Some(fill) = round.fill {
                unsafe { self.filler.ok_or(Error::State)?.end_prompt(fill) }?;
                round.fill = None;
            }
        }
        let model = self.model();
        let c = self.composition.ok_or(Error::State)?;
        let ring = c.stream_ring(round.ring)?;
        let bytes = model
            .experts()
            .format(round.layer)
            .map_err(|_| Error::Invalid)?
            .bytes;
        let rows = round.group_rows.ok_or(Error::State)?;
        let policy = self.layer_policy()?;
        let mut blobs: [MaybeUninit<ExpertBlob<'a, 'a>>; GROUP] =
            [const { MaybeUninit::uninit() }; GROUP];
        let g = c.layout();
        let (_, tables) = unsafe { c.routing(round.rows, g.top_k, g.experts) }?;
        let misses = self.group_sources(round.group)?;
        for (i, &expert) in tables.order[rows.first..rows.first + rows.experts].iter().enumerate() {
            let blob = match policy.table.target(expert)? {
                Target::Resident => unsafe {
                    self.resident
                        .as_ref()
                        .ok_or(Error::State)?
                        .blob(round.layer, expert)
                }?
                .ok_or(Error::State)?,
                Target::Probe => {
                    let at = misses.iter().position(|&e| e == expert).ok_or(Error::State)?;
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
        round.source = if round.window.is_some() {
            self.next_native_source(round)?
        } else {
            None
        };
        round.phase = Phase::GroupGpu;
        let mut stage = if round.window.is_some() {
            self.native_group(round, blobs, nodes)?
        } else {
            self.mmq_group(round, blobs, nodes)?
        };
        if let Some(source) = round.source {
            node(&mut nodes[1..], 1, source.op())?;
            stage.nodes = 2;
        }
        Ok(stage)
    }

    /// The original gather/MMQ chain over already-fenced GPU blobs. Probe
    /// groups and physical Scan intervals differ only in their source views.
    pub(super) fn mmq_group(
        &mut self,
        round: &mut PromptRound<'a>,
        blobs: &[ExpertBlob<'a, 'a>],
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let model = self.model();
        let c = self.composition.ok_or(Error::State)?;
        let buffers = c.expert_group(model, round.layer, round.rows, round.group_rows.ok_or(Error::State)?)?;
        let gate_up = c.device(DeviceBuffer::GateUpWeights)?;
        let down = c.device(DeviceBuffer::DownWeights)?;
        let gather = |phase| Gather { layer: round.layer, phase, blobs, gate_up, down };
        let mut ops: [MaybeUninit<ExpertOp<'_, 'a, 'a>>; 4] = [const { MaybeUninit::uninit() }; 4];
        let mut used = 0;
        if !round.quantized {
            ops[used].write(ExpertOp::Quantize(c.expert_input(round.layer, round.rows)?));
            used += 1;
        }
        ops[used].write(ExpertOp::Group(Group { gather: gather(mmq::Phase::GateUp), product: buffers.gate_up }));
        ops[used + 1].write(ExpertOp::Hidden(buffers.hidden));
        ops[used + 2].write(ExpertOp::Group(Group { gather: gather(mmq::Phase::Down), product: buffers.down }));
        let ops = unsafe { core::slice::from_raw_parts(ops.as_ptr().cast::<ExpertOp<'_, 'a, 'a>>(), used + 3) };
        let plans = [GroupPlan {
            layer: round.layer,
            table: c.host(HostBuffer::Bounds)?,
            routed: c.host(HostBuffer::Routed)?,
            slots: c.host(HostBuffer::Slots)?,
            ops,
            exchange: None,
            join: Some(self.layer_policy()?),
        }];
        let stage = self.prompt_program(round, 1 << S::GROUPS, &plans, nodes)?;
        round.quantized = true;
        Ok(stage)
    }

}
