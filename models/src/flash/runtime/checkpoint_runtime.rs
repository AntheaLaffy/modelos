// SPDX-License-Identifier: MIT
//! Conversation retention on the existing Instance lifecycle and Version owner.
use super::checkpoints::save::ConversationCheckpoint;
use super::*;
use modelos_core::memory::state::{self, transfer::Direction};

pub(super) struct RestoreStep<'a> {
    key: ConversationCheckpoint,
    batch: &'a [Work],
    phase: Phase,
}

impl<'a> FlashSlot<'a> {
    fn conversation_idle(&self) -> bool {
        self.restore_step.is_none()
            && self.program.is_none()
            && self.native.is_none()
            && self.round.is_none()
    }
    /// Select this idle bank's live key or a retained running-state snapshot.
    /// The engine still schedules its last input for the sampling window.
    pub(super) fn conversation_resume(
        &mut self,
        prompt: &[u32],
    ) -> Option<(u32, usize, Option<ConversationCheckpoint>)> {
        if !self.conversation_idle() || self.restore_needed.is_some() {
            return None;
        }
        let native = self.native_execution.as_ref()?;
        let cache = self.conversation.as_mut()?;
        let mut best = None;
        for bank in 0..native.layout().banks {
            if self
                .requests
                .iter()
                .flatten()
                .any(|r| r.bank == Some(bank as usize))
            {
                continue;
            }
            if cache.live_version(bank) != native.version(bank) {
                cache.discard_live(bank);
            }
            let candidate = match cache.resume(bank, prompt) {
                Some(CheckpointResume::Live { position }) => Some((bank, position, None)),
                Some(CheckpointResume::Snapshot { position, snapshot })
                    if self.registry.is_some() =>
                {
                    Some((bank, position, Some(snapshot)))
                }
                _ => None,
            };
            if let Some(candidate) = candidate {
                // As in the source's slot_source scan, deepest wins; a live
                // session at equal depth avoids a restore.
                if best.is_none_or(
                    |(_, position, snapshot): (_, usize, Option<ConversationCheckpoint>)| {
                        candidate.1 > position
                            || candidate.1 == position
                                && snapshot.is_some()
                                && candidate.2.is_none()
                    },
                ) {
                    best = Some(candidate);
                }
            }
        }
        best
    }
    /// Capture a stable consumed key before the Request buffer is reusable.
    /// An in-flight or recovery-masked bank supplies no live state receipt.
    pub(super) fn retain_conversation(&mut self, request: usize) -> Result<()> {
        if !self.conversation_idle() || self.restore_needed.is_some() {
            return Ok(());
        }
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        let Some(bank) = r.bank else {
            return Ok(());
        };
        let Some(version) = self
            .native_execution
            .as_ref()
            .and_then(|f| f.version(bank as u32))
        else {
            return Ok(());
        };
        if version.position == 0 || version.position != u64::from(r.frontier) {
            return Ok(());
        }
        let tokens = r.prompt.get(..r.frontier as usize).ok_or(Error::State)?;
        if let Some(cache) = self.conversation.as_mut() {
            // Whole-Step publication is the only source of the Version above;
            // all Programs/readers drained, and Request/live key are disjoint.
            unsafe { cache.record_live(bank as u32, version, tokens) }?;
        }
        Ok(())
    }
    pub(super) fn invalidate_conversation(&mut self) {
        if let Some(cache) = self.conversation.as_mut() {
            for bank in 0..self
                .native_execution
                .as_ref()
                .map_or(0, |f| f.layout().banks)
            {
                cache.invalidate(bank);
            }
        }
    }
    pub(super) fn conversation_writing(
        &mut self,
        request: usize,
        bank: usize,
        position: u32,
    ) -> Result<()> {
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        if let Some(cache) = self.conversation.as_mut() {
            cache.rewriting(bank as u32, &r.prompt[..r.count], position as usize);
        }
        self.conversation_inputs(request, bank, position)
    }
    pub(super) fn conversation_inputs(
        &mut self,
        request: usize,
        bank: usize,
        position: u32,
    ) -> Result<()> {
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        let prefix = r.prompt.get(..position as usize).ok_or(Error::State)?;
        if let Some(cache) = self.conversation.as_mut() {
            cache.rewriting_slot(bank as u32, &r.prompt[..r.count], position as usize);
            // Same drained owner and disjoint charged key as release. The
            // key is frozen, not eligible live state during the new writes.
            unsafe { cache.begin_inputs(bank as u32, prefix) }?;
        }
        Ok(())
    }
    pub(super) fn prepare_conversation_restore(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        if !self.conversation_idle() || nodes.is_empty() || batch.is_empty() {
            return Err(Error::State);
        }
        let key = self.restore_needed.ok_or(Error::State)?;
        let native = self.native_execution.as_ref().ok_or(Error::State)?;
        let frame = native.conversation();
        // A cancelled restore retains this exact slot. Prune only after its
        // dependency key, even if the next Step belongs to another request.
        let tokens = unsafe { frame.tokens(key.slot) }?;
        if super::checkpoints::save::consumed(key.version, tokens)?.len() != tokens.len() {
            return Err(Error::Stale);
        }
        let bank = self.state_bank(key.bank as usize).ok_or(Error::State)?;
        if bank.selected() != key.bank {
            return Err(Error::Invalid);
        }
        self.conversation.as_mut().ok_or(Error::State)?.rewriting(
            key.bank,
            tokens,
            key.version.position as usize,
        );
        unsafe {
            self.conversation
                .as_mut()
                .ok_or(Error::State)?
                .begin_inputs(key.bank, tokens)
        }?;
        let mappings = self.mappings;
        let plan =
            unsafe { frame.plan(self.model(), key.slot, bank, mappings, Direction::Restore) }
                .map_err(|_| Error::Invalid)?;
        let mut copies = [(0, 0, 0); MAX_COPIES];
        let count = unsafe { native.transfer_copies(&plan, &mut copies) }?;
        drop(plan);
        let registry = self.registry.ok_or(Error::State)?;
        let mut storage = self.storage.take().ok_or(Error::State)?;
        let keep = Keep::snapshot(&mut storage);
        // Restore contains only the exact C5 transfer plan. Record its
        // ordered COPY sites directly; it has no architecture graph or bank
        // kernels to lower. The transfer still borrows the actual bank above.
        let private = [storage.descriptors, storage.push, storage.signal];
        let timing = storage.timing.map(|timing| timing.range());
        let compiled = self.model().record_sequence(
            registry,
            storage,
            Key {
                program: serial,
                segment: 0,
                bindings: self.activation_id,
            },
            batch,
            mappings,
            |sequence| {
                for &(source, destination, bytes) in &copies[..count] {
                    let source = crate::flash::program::locate(mappings, source, bytes)?;
                    let destination = crate::flash::program::locate(mappings, destination, bytes)?;
                    if timing
                        .is_some_and(|range| source.overlaps(range) || destination.overlaps(range))
                    {
                        return Err(modelos_core::gpu::Error::Invalid);
                    }
                    crate::flash::program::copy_range(
                        source,
                        destination,
                        registry,
                        &private,
                        mappings,
                        sequence,
                    )?;
                }
                Ok(())
            },
        );
        let compiled = match compiled {
            Ok(compiled) => compiled,
            Err(_) => {
                self.storage = Some(unsafe { keep.restore() });
                return Err(Error::Invalid);
            }
        };
        let op = compiled.op();
        self.program = Some(compiled);
        let prepared = (|| {
            let submission = unsafe { self.program.as_ref().unwrap().owner_submission(mappings) }
                .map_err(|_| Error::Invalid)?;
            self.device
                .as_mut()
                .ok_or(Error::State)?
                .prepare(submission)
        })();
        if let Err(error) = prepared {
            self.storage = self.program.take().map(Compiled::into_storage);
            return Err(error);
        }
        self.serial = serial;
        self.restore_step = Some(RestoreStep { key, batch, phase });
        nodes[0] = Node {
            device: 0,
            op,
            after: &[],
        };
        Ok(1)
    }
    pub(super) fn continue_conversation_restore(
        &mut self,
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<os_model::RoundStage> {
        if serial != self.serial {
            return Err(Error::Stale);
        }
        self.reclaim_prompt_program()?;
        let restored = self.restore_step.take().ok_or(Error::State)?;
        let native = self.native_execution.as_ref().ok_or(Error::State)?;
        // The exact copy-only Program drained at entry; its successful actual
        // data/MMU fence authorizes Memory's canonical Version rebase.
        if unsafe {
            state::copy_version(
                native.version_record(restored.key.bank)?,
                &restored.key.version,
            )
        } != 0
        {
            self.restore_step = Some(restored);
            return Err(Error::Invalid);
        }
        if native.saved_for(restored.key.bank).is_some() {
            native.release_saved(restored.key.bank);
        }
        native.published(restored.key.bank);
        self.restore_needed = None;
        if restored.batch.iter().try_fold(true, |answered, &work| {
            Ok::<_, Error>(answered && self.answer(work)?.is_some())
        })? {
            // The actual COPY already supplied this Work's committed state.
            // Seal that same Step; retirement delivers its original answers.
            self.restore_step = Some(restored);
            return Ok(os_model::RoundStage { nodes: 0, sealed: true });
        }
        let nodes = self.prepare(restored.phase, restored.batch, serial, nodes)?;
        Ok(os_model::RoundStage {
            nodes,
            sealed: !self.round_open(),
        })
    }
    pub(super) fn retire_conversation_restore(
        &mut self,
        proof: RetiredStep<'_>,
        out: &mut [u32],
    ) -> Result<()> {
        let pending = self.restore_step.as_ref().ok_or(Error::State)?;
        let (serial, batch) = match &proof {
            Ok(done) => (done.id(), done.batch()),
            Err(drained) => (drained.id(), drained.batch()),
        };
        if serial != self.serial || batch != pending.batch {
            return Err(Error::Stale);
        }
        if out.len() != pending.batch.len() || proof.is_ok() && self.restore_needed.is_some() {
            return Err(Error::State);
        }
        self.reclaim_prompt_program()?;
        if proof.is_ok() {
            for (&work, output) in self.restore_step.as_ref().unwrap().batch.iter().zip(out) {
                *output = self.answer(work)?.ok_or(Error::State)?;
            }
        }
        // Cancellation before publication preserves the exact restore key.
        // Successful COPY retirement needs no empty CPU acknowledgement.
        self.restore_step = None;
        Ok(())
    }
}
