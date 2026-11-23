// SPDX-License-Identifier: MIT
//! Conversation retention on the existing Instance lifecycle and Version owner.
use super::checkpoints::save::{ConversationCheckpoint, ConversationRestore};
use super::*;
use modelos_core::memory::state;

pub(super) struct RestoreStep<'a> {
    key: ConversationCheckpoint,
    transfer: ConversationRestore<'a>,
    batch: &'a [Work],
    phase: Phase,
}

impl<'a> FlashSlot<'a> {
    fn conversation_idle(&self) -> bool {
        self.restore_step.is_none()
            && self.prepared.is_none()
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
        let cache = self.conversation.as_mut()?;
        let bank = cache.bank()?;
        if self
            .requests
            .iter()
            .flatten()
            .any(|r| r.bank == Some(bank as usize))
        {
            return None;
        }
        if cache.live_version() != self.native_execution.as_ref()?.version(bank) {
            cache.discard_live();
        }
        match cache.resume(bank, prompt)? {
            CheckpointResume::Live { position } => {
                let current = self.native_execution.as_ref()?.version(bank)?;
                (cache.live_version() == Some(current)).then_some((bank, position, None))
            }
            CheckpointResume::Snapshot { position, snapshot } => (self.registry.is_some()
                && self.composition.is_some())
            .then_some((bank, position, Some(snapshot))),
        }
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
            cache.rewriting(bank as u32, tokens, tokens.len());
            // Whole-Step publication is the only source of the Version above;
            // all Programs/readers drained, and Request/spare are disjoint.
            unsafe { cache.record_live(version, tokens) }?;
        }
        Ok(())
    }
    pub(super) fn invalidate_conversation(&mut self) {
        if let Some(cache) = self.conversation.as_mut() {
            if let Some(bank) = cache.bank() {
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
        self.conversation.as_mut().ok_or(Error::State)?.rewriting(
            key.bank,
            tokens,
            key.version.position as usize,
        );
        let transfer = unsafe { frame.prepare_restore(key, serial) }?;
        let bank = self.state_bank(key.bank as usize).ok_or(Error::State)?;
        let mappings = self.mappings;
        let plan =
            unsafe { transfer.plan(self.model(), bank, mappings) }.map_err(|_| Error::Invalid)?;
        let mut copies = [(0, 0, 0); MAX_COPIES];
        let count = unsafe { native.transfer_copies(&plan, &mut copies) }?;
        drop(plan);
        let composition = self.composition.as_ref().ok_or(Error::State)?;
        let registry = self.registry.ok_or(Error::State)?;
        let mut storage = self.storage.take().ok_or(Error::State)?;
        let keep = Keep::snapshot(&mut storage);
        let compiled = self.model().compile_graph_with_copies(
            &composition.graph,
            0..1,
            0,
            1,
            composition.arena.address(),
            composition,
            &[],
            &[],
            bank,
            None,
            registry,
            storage,
            Key {
                program: serial,
                segment: 0,
                bindings: self.activation_id,
            },
            batch,
            mappings,
            &copies[..count],
            crate::flash::vocabulary::MtpRows::all(1),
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
        self.restore_step = Some(RestoreStep {
            key,
            transfer,
            batch,
            phase,
        });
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
        if native
            .saved()
            .is_some_and(|saved| saved.bank == restored.key.bank)
        {
            native.release_saved();
        }
        native.published(restored.key.bank);
        self.restore_needed = None;
        drop(restored.transfer);
        let nodes = self.prepare(restored.phase, restored.batch, serial, nodes)?;
        Ok(os_model::RoundStage {
            nodes,
            sealed: !self.round_open(),
        })
    }
    pub(super) fn retire_conversation_restore(
        &mut self,
        step: &dyn DrainedStep,
        out: &mut [u32],
        publish: bool,
    ) -> Result<()> {
        let pending = self.restore_step.as_ref().ok_or(Error::State)?;
        if step.step_id() != self.serial || step.batch() != pending.batch {
            return Err(Error::Stale);
        }
        if !step.is_drained() || publish || out.len() != pending.batch.len() {
            return Err(Error::State);
        }
        self.reclaim_prompt_program()?;
        let pending = self.restore_step.take().ok_or(Error::State)?;
        // Cancellation may have copied only part of the running state.
        // Preserve restore_needed and its immutable slot until retry/reset.
        match unsafe { pending.transfer.retire(step, false, core::ptr::null_mut()) } {
            Ok(false) => Ok(()),
            _ => Err(Error::State),
        }
    }
}
