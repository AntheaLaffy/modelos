// SPDX-License-Identifier: MIT
//! Native state continuation on the existing open Step and Memory transfer path.
use super::*;
use modelos_core::memory::state::{self, transfer::Direction, Commit};

impl<'a> FlashSlot<'a> {
    /// Prepare from the activation's own native storage. State save/restore,
    /// target Commit, drafter and Version publication use this same Step.
    /// The caller's between-Step plan still supplies tokens and draft count.
    /// # Safety
    /// All prior users of the bound native argument/workspace Objects drained;
    /// supplied tokens are this exact admitted Work's immutable input sequence.
    /// Keep the activation, bank and mappings through cancellation/recovery.
    pub unsafe fn prepare_owned_native_window(
        &mut self,
        tokens: &[u32],
        drafts: u32,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        if self.native.is_some() || self.round.is_some() || self.program.is_some() {
            return Err(Error::State);
        }
        let work = *batch
            .first()
            .filter(|_| batch.len() == 1)
            .ok_or(Error::Invalid)?;
        let request = self.slot(work)?;
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        let bank = r.bank.unwrap_or(0);
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
        let end = work
            .position
            .checked_add(u32::try_from(tokens.len()).map_err(|_| Error::Capacity)?)
            .ok_or(Error::Capacity)?;
        if tokens.is_empty()
            || tokens.len() > MAX_WINDOW
            || end as u64 > self.model().image().description().context
            || drafts > MAX_WINDOW as u32
            || self
                .requests
                .iter()
                .enumerate()
                .any(|(i, r)| i != request && r.as_ref().is_some_and(|r| r.bank == Some(bank)))
        {
            return Err(Error::Invalid);
        }
        if (work.position as usize) < r.count {
            if tokens.len() != work.count as usize
                || r.prompt.get(work.position as usize..end as usize) != Some(tokens)
            {
                return Err(Error::Invalid);
            }
        }
        if r.bank.is_some() {
            let version = match frame.saved().filter(|s| s.bank as usize == bank) {
                Some(saved) => saved.version,
                None => frame.version(bank as u32).ok_or(Error::State)?,
            };
            if version.position != u64::from(work.position) {
                return Err(Error::Stale);
            }
        } else if work.position != 0 {
            return Err(Error::State);
        }
        let window = frame.window(self.model(), tokens, work.position, tokens.len() == 1, true)?;
        // Catch up accepted rows even when this plan asks for no new drafts.
        let mtp = frame.mtp(self.model(), Work { count: 1, ..work })?;
        self.prepare_native_window_inner(window, Some(mtp), drafts, batch, serial, nodes, true)
    }
    /// Untracked capture/standalone ports cannot reuse a bank needing restore.
    pub(in crate::flash::runtime) fn native_untracked(&self) -> Result<()> {
        if let Some(frame) = self.native_execution.as_ref() {
            frame.untracked()?;
        }
        Ok(())
    }
    pub(in crate::flash::runtime) fn native_begin_state(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
        if let Some(saved) = frame.saved() {
            r.copied = unsafe {
                frame.recovery_copies(
                    self.model(),
                    self.state_bank(saved.bank as usize).ok_or(Error::State)?,
                    saved.version.position,
                    r.operands,
                    Direction::Restore,
                    &mut r.copies,
                )
            }?;
            r.phase = Phase::NativeRestore;
            return self.prompt_program(r, 0, &[], nodes);
        }
        self.native_state_prelude(r, nodes)
    }
    fn native_state_prelude(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        // CPU in-place reset is deferred until the old recovery completed too.
        r.copied = if r.reset {
            self.native_execution
                .as_ref()
                .ok_or(Error::State)?
                .resetting(r.bank as u32);
            self.round_copies(None, None, &[r.bank], &mut r.copies)?
        } else {
            0
        };
        r.phase = Phase::Prelude;
        self.prompt_program(r, 1 << S::PRELUDE, &[], nodes)
    }
    pub(in crate::flash::runtime) fn native_restored(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
        let saved = frame.saved().ok_or(Error::State)?;
        // Exact restore Program reclaimed at entry; metadata follows its fence.
        let rc = unsafe { state::copy_version(frame.version_record(saved.bank)?, &saved.version) };
        if rc != 0 {
            return Err(Error::Invalid);
        }
        frame.release_saved();
        self.native_state_prelude(r, nodes)
    }
    pub(in crate::flash::runtime) fn native_save(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        self.uploaded.set(true);
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
        let record = unsafe { frame.version_record(r.bank as u32) }?;
        if r.reset && unsafe { state::initialize(record) } != 0 {
            return Err(Error::Invalid);
        }
        let version = unsafe { record.read() }
            .checkpoint()
            .map_err(|_| Error::State)?;
        if version.position != u64::from(r.position) {
            return Err(Error::Stale);
        }
        r.copied = unsafe {
            frame.recovery_copies(
                self.model(),
                self.state_bank(r.bank).ok_or(Error::State)?,
                version.position,
                r.operands,
                Direction::Save,
                &mut r.copies,
            )
        }?;
        r.phase = Phase::NativeSave;
        self.prompt_program(r, 0, &[], nodes)
    }
    pub(in crate::flash::runtime) fn native_saved(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
        let version = unsafe { frame.version_record(r.bank as u32)?.read() };
        version.checkpoint().map_err(|_| Error::State)?;
        // Keep the real saved payload until publication OR a later restore.
        frame.remember(r.bank as u32, version);
        r.phase = Phase::Route;
        self.prompt_program(
            r,
            (1 << S::ATTENTION) | (1 << S::ROUTE) | (1 << S::INPUT) | (1 << S::SHARED),
            &[],
            nodes,
        )
    }
}

pub(super) fn publish(
    r: &PromptRound<'_>,
    request: &mut Request,
    frame: &NativeExecutionFrame<'_>,
    vocab: u32,
    out: &mut [u32],
) -> Result<()> {
    let work = r.batch.first().ok_or(Error::State)?;
    if request.work.handle != work.handle || request.work.request != work.request {
        return Err(Error::Stale);
    }
    if r.window.is_none() {
        return publish_prefix(r, request, frame, out);
    }
    let window = r.window.ok_or(Error::State)?;
    let tail = r.native_tail.as_ref().ok_or(Error::State)?;
    let saved = frame.saved().ok_or(Error::State)?;
    let end = r.position.checked_add(tail.keep).ok_or(Error::Capacity)? as usize;
    if saved.bank as usize != r.bank
        || saved.version.position != u64::from(r.position)
        || tail.keep == 0
        || tail.keep > r.rows
        || end >= MAX_PROMPT
        || tail.generated as usize > MAX_WINDOW
        || out.len() != 1
    {
        return Err(Error::State);
    }
    let targets = unsafe { window.target_tokens(vocab) }?;
    let mut drafts = [0; MAX_WINDOW];
    for (i, draft) in drafts.iter_mut().take(tail.generated as usize).enumerate() {
        *draft = unsafe { tail.frame.as_ref().ok_or(Error::State)?.output(i as u32) }?.0;
        if *draft >= vocab {
            return Err(Error::Invalid);
        }
    }
    let answer = if tail.known {
        if end > request.count {
            return Err(Error::State);
        }
        if end < request.count {
            request.prompt[end]
        } else {
            targets[tail.keep as usize - 1]
        }
    } else {
        targets[0]
    };
    // These are actual immutable inputs, not target IDs or newly emitted text.
    let tokens = window.inputs().tokens();
    commit_inputs(r, frame, tokens, tail.keep)?;
    // Everything below was validated above; publication cannot fail halfway.
    if tail.known {
        if end == request.count {
            request.prompt[end] = answer;
        }
    } else {
        request.prompt[r.position as usize + 1..=end]
            .copy_from_slice(&targets[..tail.keep as usize]);
    }
    request.bank = Some(r.bank);
    request.frontier = end as u32;
    request.drafts = drafts;
    request.draft_count = tail.generated as usize;
    request.drafts_at = end as u32;
    frame.release_saved();
    frame.published(r.bank as u32);
    out[0] = answer;
    Ok(())
}

fn publish_prefix(
    r: &PromptRound<'_>,
    request: &mut Request,
    frame: &NativeExecutionFrame<'_>,
    out: &mut [u32],
) -> Result<()> {
    let end = r.position.checked_add(r.rows).ok_or(Error::Capacity)? as usize;
    if end >= request.count || out.len() != 1 {
        return Err(Error::State);
    }
    let tokens = r.inputs.as_ref().ok_or(Error::State)?.tokens;
    let answer = request.prompt[end];
    commit_inputs(r, frame, tokens, r.rows)?;
    request.bank = Some(r.bank);
    request.frontier = end as u32;
    request.draft_count = 0;
    request.drafts_at = end as u32;
    frame.release_saved();
    frame.published(r.bank as u32);
    out[0] = answer;
    Ok(())
}

fn commit_inputs(
    r: &PromptRound<'_>,
    frame: &NativeExecutionFrame<'_>,
    tokens: &[u32],
    keep: u32,
) -> Result<()> {
    let saved = frame.saved().ok_or(Error::State)?;
    if saved.bank as usize != r.bank
        || saved.version.position != u64::from(r.position)
        || tokens.len() != r.rows as usize
    {
        return Err(Error::Stale);
    }
    let record = unsafe { frame.version_record(r.bank as u32) }?;
    if unsafe { record.read() } != saved.version {
        return Err(Error::Stale);
    }
    let item = Commit {
        version: record,
        tokens: tokens.as_ptr().cast(),
        rows: r.rows,
        keep,
        position: u64::from(r.position),
    };
    if unsafe { state::commit_batch(&item, 1) } != 0 {
        return Err(Error::Invalid);
    }
    Ok(())
}
