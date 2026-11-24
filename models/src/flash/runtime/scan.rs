// SPDX-License-Identifier: MIT
//! Whole-layer id-order streaming. RAM sources end at the staging CE fence;
//! their next generation can fill while original kernels read the held ring.
use super::*;
use crate::flash::expert::{Gather, Group, ScanBatch};

impl<'a> FlashSlot<'a> {
    fn scan_source(&self, round: &PromptRound<'a>, first: u32) -> Result<PromptSource> {
        let model = self.model();
        let experts = model.experts().experts();
        if first >= experts {
            return Err(Error::Invalid);
        }
        let count = (experts - first).min(GROUP as u32) as usize;
        let ids: [u32; GROUP] = core::array::from_fn(|i| first + i as u32);
        unsafe {
            self.filler.ok_or(Error::State)?.prepare_prompt_source(
                model,
                round.layer,
                &ids[..count],
                round.rows,
            )
        }
    }
    pub(super) fn prompt_scan_source(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let source = self.scan_source(round, round.scan_first)?;
        round.source = Some(source);
        round.phase = Phase::ScanSource;
        self.prompt_source(round, source, nodes)
    }
    pub(super) fn prompt_scan_stage(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        if round.staged.is_some() {
            return self.prompt_scan_after_stage(round, nodes);
        }
        let filler = self.filler.ok_or(Error::State)?;
        let fill = unsafe { filler.claim_prompt_source(round.source.ok_or(Error::State)?) }?;
        round.source = None;
        round.fill = Some(fill);
        let model = self.model();
        let count = (model.experts().experts() - round.scan_first).min(GROUP as u32) as usize;
        let c = self.composition.as_ref().ok_or(Error::State)?;
        let mut sources: [MaybeUninit<ExpertBlob<'a, 'a>>; GROUP] =
            [const { MaybeUninit::uninit() }; GROUP];
        for (i, out) in sources[..count].iter_mut().enumerate() {
            out.write(unsafe { filler.prompt_blob(model, fill, i, round.operands) }?.weights);
        }
        let sources = unsafe {
            core::slice::from_raw_parts(sources.as_ptr().cast::<ExpertBlob<'a, 'a>>(), count)
        };
        let ops = [ExpertOp::ScanStage(ScanBatch {
            layer: round.layer,
            first: round.scan_first,
            sources,
            ring: c.stream_ring(round.ring)?,
        })];
        let plans = [GroupPlan {
            layer: round.layer,
            table: c.host(HostBuffer::Bounds)?,
            routed: if let Some(window) = round.window {
                window.layer(round.layer)?.host(NativeHost::Routed)?
            } else {
                c.host(HostBuffer::Routed)?
            },
            slots: c.host(HostBuffer::Slots)?,
            ops: &ops,
            exchange: None,
            join: Some(unsafe { c.join_policy(round.layer, round.rows, self.serial) }?),
        }];
        round.phase = Phase::ScanStage;
        self.prompt_program(round, 1 << S::GROUPS, &plans, nodes)
    }
    pub(super) fn prompt_scan_after_stage(
        &mut self,
        round: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let model = self.model();
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let count = (g.experts - round.scan_first).min(GROUP as u32);
        // Either the original copy Program or the independent transfer
        // fenced. No subsequent kernel reads this RAM source.
        if let Some(staged) = round.staged.take() {
            if staged != count as usize {
                return Err(Error::State);
            }
        } else {
            unsafe {
                self.filler
                    .ok_or(Error::State)?
                    .end_prompt(round.fill.ok_or(Error::State)?)
            }?;
            round.fill = None;
        }
        let c = self.composition.as_mut().ok_or(Error::State)?;
        let (_, mut tables) = unsafe { c.routing(round.rows, g.top_k, g.experts) }?;
        let group = tables.scan_group(round.summary, round.scan_first, count)?;
        if round.scan_first + count < g.experts {
            round.source = Some(self.scan_source(round, round.scan_first + count)?);
        }
        let Some(group) = group else {
            if let Some(source) = round.source {
                round.scan_first += count;
                round.phase = Phase::ScanSource;
                return node(nodes, 1, source.op());
            }
            return self.prompt_tail(round, nodes);
        };
        if round.source.is_some() && nodes.len() < 2 {
            return Err(Error::Capacity);
        }
        let model = self.model();
        let c = self.composition.as_mut().ok_or(Error::State)?;
        let (_, tables) = unsafe { c.routing(round.rows, g.top_k, g.experts) }?;
        round.members[..group.experts]
            .copy_from_slice(&tables.order[group.first..group.first + group.experts]);
        let ring = c.stream_ring(round.ring)?;
        let f = model
            .experts()
            .format(round.layer)
            .map_err(|_| Error::Invalid)?;
        let mut blobs: [MaybeUninit<ExpertBlob<'a, 'a>>; GROUP] =
            [const { MaybeUninit::uninit() }; GROUP];
        for (out, &expert) in blobs[..group.experts]
            .iter_mut()
            .zip(&round.members[..group.experts])
        {
            // The full-blob stage's accepted GPU completion initialized this
            // exact interval. The owner keeps the ring until this compute drains.
            out.write(
                unsafe {
                    ExpertBlob::after_transfer(
                        model,
                        round.layer,
                        expert,
                        view(
                            ring,
                            u64::from(expert - round.scan_first) * f.bytes,
                            f.bytes,
                        )?,
                    )
                }
                .map_err(|_| Error::Invalid)?,
            );
        }
        let blobs = unsafe {
            core::slice::from_raw_parts(blobs.as_ptr().cast::<ExpertBlob<'a, 'a>>(), group.experts)
        };
        if round.window.is_some() {
            round.phase = Phase::ScanCompute;
            let targets = [modelos_core::model::join::Target::Probe; GROUP];
            let mut stage = self.native_group(round, blobs, &targets[..group.experts], nodes)?;
            if let Some(source) = round.source {
                node(&mut nodes[1..], 1, source.op())?;
                stage.nodes = 2;
            }
            return Ok(stage);
        }
        let buffers = c.expert_group(model, round.layer, round.rows, group)?;
        let gate_up = c.device(DeviceBuffer::GateUpWeights)?;
        let down = c.device(DeviceBuffer::DownWeights)?;
        let gather = |phase| Gather {
            layer: round.layer,
            phase,
            blobs,
            gate_up,
            down,
        };
        let mut ops: [MaybeUninit<ExpertOp<'_, 'a, 'a>>; 4] = [const { MaybeUninit::uninit() }; 4];
        let mut used = 0;
        if !round.scan_quantized {
            ops[used].write(ExpertOp::Quantize(c.expert_input(round.layer, round.rows)?));
            used += 1;
        }
        ops[used].write(ExpertOp::ScanGroup(Group {
            gather: gather(mmq::Phase::GateUp),
            product: buffers.gate_up,
        }));
        used += 1;
        ops[used].write(ExpertOp::Hidden(buffers.hidden));
        used += 1;
        ops[used].write(ExpertOp::ScanGroup(Group {
            gather: gather(mmq::Phase::Down),
            product: buffers.down,
        }));
        used += 1;
        let ops = unsafe {
            core::slice::from_raw_parts(ops.as_ptr().cast::<ExpertOp<'_, 'a, 'a>>(), used)
        };
        let plans = [GroupPlan {
            layer: round.layer,
            table: c.host(HostBuffer::Bounds)?,
            routed: if let Some(window) = round.window {
                window.layer(round.layer)?.host(NativeHost::Routed)?
            } else {
                c.host(HostBuffer::Routed)?
            },
            slots: c.host(HostBuffer::Slots)?,
            ops,
            exchange: None,
            join: Some(unsafe { c.join_policy(round.layer, round.rows, self.serial) }?),
        }];
        round.phase = Phase::ScanCompute;
        let mut stage = self.prompt_program(round, 1 << S::GROUPS, &plans, nodes)?;
        round.scan_quantized = true;
        if let Some(source) = round.source {
            node(&mut nodes[1..], 1, source.op())?;
            stage.nodes = 2;
        }
        Ok(stage)
    }
}
