// SPDX-License-Identifier: MIT
//! Conversation copies append to the existing owned round, after Commit/MTP.
use super::*;

impl<'a> FlashSlot<'a> {
    pub(in crate::flash::runtime) fn conversation_save_round(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let group = if let Some(plan) = r.banked.as_ref() {
            let tracked = self.conversation.as_ref().and_then(|c| c.bank());
            let Some(group) = plan.groups[..plan.count]
                .iter()
                .flatten()
                .find(|g| Some(g.bank as u32) == tracked)
                .copied()
            else {
                return Ok(RoundStage::COMPLETE);
            };
            Some(group)
        } else {
            None
        };
        let request_index = if let Some(g) = group {
            match self.slot(g.work) {
                Ok(i) => i,
                Err(_) => return Ok(RoundStage::COMPLETE),
            }
        } else {
            r.request
        };
        let request = self.requests[request_index].as_ref().ok_or(Error::State)?;
        let work = if let Some(g) = group {
            &r.batch[g.index]
        } else {
            r.batch.first().ok_or(Error::State)?
        };
        if request.work.handle != work.handle || request.work.request != work.request {
            return Err(Error::Stale);
        }
        let keep = group.map_or_else(
            || r.native_tail.as_ref().map_or(r.rows, |tail| tail.keep),
            |g| g.rows,
        );
        let position = group.map_or(r.position, |g| g.work.position);
        let end = position.checked_add(keep).ok_or(Error::Capacity)? as usize;
        // Strata checkpoints completed prompt chunks; its final input belongs
        // to the first sampling window and the finished state stays live.
        if end >= request.count || !request.checkpoints.due(end) {
            return Ok(RoundStage::COMPLETE);
        }
        let native = self.native_execution.as_ref().ok_or(Error::State)?;
        let version = if let Some(g) = group {
            native_batch::projected(g, &r.window.ok_or(Error::State)?, native)?
        } else {
            native_state::projected(r, native)?
        };
        let Some(cache) = self.conversation.as_mut() else {
            return Ok(RoundStage::COMPLETE);
        };
        let Some(save) =
            (unsafe { cache.prepare_save(version, &request.prompt[..end], self.serial) })?
        else {
            return Ok(RoundStage::COMPLETE);
        };
        let bank = self
            .state_bank(group.map_or(r.bank, |g| g.bank))
            .ok_or(Error::State)?;
        let plan =
            unsafe { save.plan(self.model(), bank, r.operands) }.map_err(|_| Error::Invalid)?;
        r.copied = unsafe { native.transfer_copies(&plan, &mut r.copies) }?;
        drop(plan);
        r.conversation_save = Some(save);
        r.after_save = Some(r.phase);
        r.phase = Phase::ConversationSave;
        self.prompt_program(r, 0, &[], nodes)
    }
    pub(in crate::flash::runtime) fn retire_conversation_save(
        &mut self,
        step: &dyn DrainedStep,
        publish: bool,
    ) -> Result<()> {
        let r = self.native.as_mut().ok_or(Error::State)?;
        if let Some(save) = r.conversation_save.take() {
            match unsafe { save.retire(step, publish) } {
                Ok(Some(completed)) => self
                    .conversation
                    .as_mut()
                    .ok_or(Error::State)?
                    .saved(completed)?,
                Ok(None) => {}
                Err((error, save)) => {
                    r.conversation_save = Some(save);
                    return Err(error);
                }
            }
        }
        if publish && r.banked.is_some() {
            let tracked = self.conversation.as_ref().and_then(|c| c.bank());
            for g in r
                .banked
                .as_ref()
                .unwrap()
                .groups
                .iter()
                .flatten()
                .filter(|g| Some(g.bank as u32) == tracked)
            {
                if let Some(request) =
                    self.requests.iter_mut().flatten().find(|q| {
                        q.work.handle == g.work.handle && q.work.request == g.work.request
                    })
                {
                    if (request.frontier as usize) < request.count {
                        let _ = request.checkpoints.after_chunk(request.frontier as usize);
                    }
                }
            }
        } else if publish {
            let request = self.requests[r.request].as_mut().ok_or(Error::State)?;
            if (request.frontier as usize) < request.count {
                let _ = request.checkpoints.after_chunk(request.frontier as usize);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl<'a> FlashSlot<'a> {
    /// Metadata fixture starting at the completed producer boundary. Kernel
    /// arithmetic and tensor payloads are not executed or asserted here.
    pub(in crate::flash::runtime) unsafe fn test_checkpoint_round(
        &mut self,
        batch: &'a [Work],
        serial: u64,
        window: bool,
    ) -> Result<()> {
        let work = batch[0];
        let request = self.slot(work)?;
        let bank = self.requests[request].as_ref().unwrap().bank.unwrap_or(0);
        self.conversation_writing(request, bank, work.position)?;
        let r = self.requests[request].as_ref().unwrap();
        let inputs = self.composition.as_ref().unwrap().prompt_inputs(
            self.model(),
            &r.prompt[..r.count],
            work.position,
            work.count,
        )?;
        let native = self.native_execution.as_ref().unwrap();
        let version = native.version_record(bank as u32)?.read();
        native.remember(bank as u32, version)?;
        let window_frame = if window {
            Some(native.window(
                self.model(),
                &r.prompt[work.position as usize..work.position as usize + work.count as usize],
                work.position,
                work.count == 1,
                true,
            )?)
        } else {
            None
        };
        let draft = if !window {
            let options = self
                .model()
                .prompt()
                .weights()
                .draft_options()
                .ok_or(Error::State)?;
            let draft = self.composition.as_ref().unwrap().draft_round(
                self.model(),
                work,
                0,
                options,
                None,
            )?;
            assert!(
                draft.is_some(),
                "the copy-only save must bypass a retained E-9 draft view"
            );
            draft
        } else {
            None
        };
        self.native = Some(PromptRound {
            batch,
            banked: None,
            operands: self.mappings,
            request,
            bank,
            rows: work.count,
            position: work.position,
            inputs: Some(inputs),
            window: window_frame,
            native_tail: window_frame.map(|_| window::NativeTail {
                frame: None,
                input: None,
                drafts: 0,
                keep: work.count,
                caught: work.count,
                generated: 0,
                known: true,
                lookup: None,
                started: 0,
            }),
            owned: true,
            reset: false,
            copies: [(0, 0, 0); MAX_COPIES],
            copied: 0,
            phase: if window {
                Phase::NativeComplete
            } else {
                Phase::Done
            },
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
            source: None,
            fill: None,
            compute: None,
            sequence: 0,
            scan_first: 0,
            scan_quantized: false,
            mtp: work.count,
            mtp_end: work.count,
            first_needed: 0,
            draft,
            conversation_save: None,
            after_save: None,
        });
        self.serial = serial;
        Ok(())
    }
}
