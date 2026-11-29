// SPDX-License-Identifier: MIT
//! Conversation copies append to the existing owned round, after Commit/MTP.
use super::*;

impl<'a> FlashSlot<'a> {
    pub(in crate::flash::runtime) fn conversation_save_round(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let candidates = r.banked.as_ref().map_or(1, |p| p.count);
        while r.conversation_next < candidates {
            let index = r.conversation_next;
            r.conversation_next += 1;
            let group = r.banked.as_ref().map(|p| p.groups[index].unwrap());
            let native = self.native_execution.as_ref().ok_or(Error::State)?;
            let save = if let Some(g) = group {
                if !g.checkpoint {
                    continue;
                }
                let window = r.window.ok_or(Error::State)?;
                let version = native_batch::projected(g, &window, native)?;
                let inputs =
                    &window.inputs().tokens()[g.first as usize..(g.first + g.rows) as usize];
                let Some(cache) = self.conversation.as_mut() else {
                    continue;
                };
                unsafe { cache.prepare_window_save(g.bank as u32, version, inputs, self.serial) }?
            } else {
                let request = self.requests[r.request].as_ref().ok_or(Error::State)?;
                let work = r.batch.first().ok_or(Error::State)?;
                if request.work.handle != work.handle || request.work.request != work.request {
                    return Err(Error::Stale);
                }
                let keep = r.native_tail.as_ref().map_or(r.rows, |t| t.keep);
                let end = r.position.checked_add(keep).ok_or(Error::Capacity)? as usize;
                if end >= request.count || !request.checkpoints.due(end) {
                    continue;
                }
                let version = native_state::projected(r, native)?;
                let Some(cache) = self.conversation.as_mut() else {
                    continue;
                };
                unsafe { cache.prepare_save(version, &request.prompt[..end], self.serial) }?
            };
            let Some(save) = save else {
                continue;
            };
            let bank_index = save.checkpoint().bank as usize;
            // Retain the reservation even if planning/compilation fails. The
            // same real Step's cancellation must retire it, not lose its slot.
            r.conversation_saves[bank_index] = Some(save);
            let save = r.conversation_saves[bank_index].as_ref().unwrap();
            let bank = self.state_bank(bank_index).ok_or(Error::State)?;
            let plan =
                unsafe { save.plan(self.model(), bank, r.operands) }.map_err(|_| Error::Invalid)?;
            r.copied = unsafe { native.transfer_copies(&plan, &mut r.copies) }?;
            drop(plan);
            r.after_save = Some(r.phase);
            r.phase = Phase::ConversationSave;
            return self.prompt_program(r, 0, &[], nodes);
        }
        Ok(RoundStage::COMPLETE)
    }
    pub(in crate::flash::runtime) fn retire_conversation_save(
        &mut self,
        step: &dyn DrainedStep,
        publish: bool,
    ) -> Result<()> {
        let r = self.native.as_mut().ok_or(Error::State)?;
        for pending in &mut r.conversation_saves {
            if let Some(save) = pending.take() {
                let key = save.checkpoint();
                match unsafe { save.retire(step, publish) } {
                    Ok(Some(completed)) => self
                        .conversation
                        .as_mut()
                        .ok_or(Error::State)?
                        .saved(completed)?,
                    Ok(None) => self
                        .conversation
                        .as_mut()
                        .ok_or(Error::State)?
                        .cancelled(key)?,
                    Err((error, save)) => {
                        *pending = Some(save);
                        return Err(error);
                    }
                }
            }
        }
        if publish {
            if let Some(plan) = r.banked.as_ref() {
                for g in plan.groups[..plan.count].iter().flatten() {
                    if let Some(request) = self.requests.iter_mut().flatten().find(|q| {
                        q.work.handle == g.work.handle && q.work.request == g.work.request
                    }) {
                        if (request.frontier as usize) < request.count {
                            let _ = request.checkpoints.after_chunk(request.frontier as usize);
                        }
                    }
                }
            } else {
                let request = self.requests[r.request].as_mut().ok_or(Error::State)?;
                if (request.frontier as usize) < request.count {
                    let _ = request.checkpoints.after_chunk(request.frontier as usize);
                }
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
            reset_at: 0,
            phase: if window {
                Phase::NativeComplete
            } else {
                Phase::Done
            },
            layer: 0,
            shared_issued: false,
            policy: None,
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
            ring: 0,
            next_missing: 0,
            transfer: None,
            staged: None,
            compute: None,
            sequence: 0,
            scan_first: 0,
            scan_quantized: false,
            mtp: work.count,
            mtp_end: work.count,
            first_needed: 0,
            draft,
            conversation_saves: [const { None }; MAX_REQUESTS],
            conversation_next: 0,
            after_save: None,
        });
        self.serial = serial;
        Ok(())
    }
}
