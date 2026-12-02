// SPDX-License-Identifier: MIT
//! Native state continuation on the existing open Step and Memory transfer path.
use super::*;
use modelos_core::log::trace;
use modelos_core::memory::state::{self, transfer::Direction, Commit};

impl<'a> FlashSlot<'a> {
    pub(in crate::flash::runtime) fn native_begin_state(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let frame = self.native_execution.ok_or(Error::State)?;
        if let Some(saved) = frame.saved() {
            r.copied = unsafe {
                frame.recovery_copies(
                    self.model(),
                    self.state_bank(saved.bank as usize).ok_or(Error::State)?,
                    saved.version.position,
                    Direction::Restore,
                    &mut r.copies,
                )
            }?;
            r.phase = Phase::NativeRestore;
            return self.prompt_program(r, 0, nodes);
        }
        self.native_bank_state(r, nodes)
    }
    /// A bank's state before the body: a reset bank's zeroing copies, then
    /// the save of what the bank holds, each a copy-only Program.
    pub(super) fn native_bank_state(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        if !r.reset {
            return self.native_save(r, nodes);
        }
        // CPU in-place reset is deferred until the old recovery completed too.
        self.native_execution
            .ok_or(Error::State)?
            .resetting(r.bank as u32);
        r.reset_at = 0;
        self.native_reset(r, nodes)
    }
    /// The next bounded prefix of the reset copies; the save once none is left.
    pub(super) fn native_reset(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        r.copied = match self.model().native_state() {
            Some(state) => state.reset_copies_from(r.bank as u32, r.reset_at, &mut r.copies)?,
            None if r.reset_at == 0 => self.round_copies(None, &[r.bank], &mut r.copies)?,
            None => 0,
        };
        if r.copied == 0 {
            return self.native_save(r, nodes);
        }
        r.reset_at += r.copied;
        r.phase = Phase::NativeReset;
        self.prompt_program(r, 0, nodes)
    }
    pub(in crate::flash::runtime) fn native_restored(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let frame = self.native_execution.ok_or(Error::State)?;
        let saved = frame.saved().ok_or(Error::State)?;
        // Exact restore Program reclaimed at entry; metadata follows its fence.
        unsafe { frame.restore_version_after_fence(saved.bank) }?;
        self.native_begin_state(r, nodes)
    }
    pub(in crate::flash::runtime) fn native_save(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        self.uploaded.set(true);
        let frame = self.native_execution.ok_or(Error::State)?;
        let record = unsafe { frame.version_record(r.bank as u32) }?;
        if r.reset && unsafe { state::initialize(record) } != 0 {
            return Err(Error::Invalid);
        }
        let version = unsafe { record.read() }
            .checkpoint()
            .map_err(|_| Error::State)?;
        r.copied = unsafe {
            frame.recovery_copies(
                self.model(),
                self.state_bank(r.bank).ok_or(Error::State)?,
                version.position,
                Direction::Save,
                &mut r.copies,
            )
        }?;
        r.phase = Phase::NativeSave;
        self.prompt_program(r, 0, nodes)
    }
    pub(in crate::flash::runtime) fn native_saved(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        if r.banked.is_some() {
            return self.native_batch_saved(r, nodes);
        }
        let frame = self.native_execution.ok_or(Error::State)?;
        let version = unsafe { frame.version_record(r.bank as u32)?.read() };
        version.checkpoint().map_err(|_| Error::State)?;
        // Keep the real saved payload until publication OR a later restore.
        frame.remember(r.bank as u32, version)?;
        // The body's Program carries PRELUDE, which binds the round's
        // copies; the save copies already ran.
        r.copied = 0;
        if r.window.is_some() {
            return self.native_body(r, nodes);
        }
        self.prompt_body(r, nodes)
    }
}

pub(super) fn publish(
    r: &PromptRound<'_>,
    request: &mut Request<'_>,
    frame: &NativeExecutionFrame<'_>,
    vocab: u32,
    out: &mut [u32],
) -> Result<()> {
    if r.window.is_none() {
        return publish_prefix(r, request, frame, out);
    }
    let window = r.window.ok_or(Error::State)?;
    let tail = r.native_tail.as_ref().ok_or(Error::State)?;
    let end = r.position.checked_add(tail.keep).ok_or(Error::Capacity)? as usize;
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
    // The diagnostic trace (`modelos_core::log::trace`, off by default): the
    // original fenced head outputs and the accepted-prefix Commit of this
    // window, not a second inference or sampler.
    if trace::ON {
        trace::positions(
            b"TRACE_WINDOW position=",
            &[
                (b"", u64::from(r.position)),
                (b" rows=", u64::from(r.rows)),
                (b" keep=", u64::from(tail.keep)),
                (b" known=", u64::from(tail.known)),
                (b" generated=", u64::from(tail.generated)),
                (b" lookup=", u64::from(tail.lookup.is_some())),
                (b" matched=", tail.lookup.unwrap_or(0) as u64),
                (b" bank=", r.bank as u64),
            ],
        );
        if !tail.known {
            for (row, (&input, &target)) in tokens.iter().zip(targets).enumerate() {
                trace::positions(
                    b"TRACE_ROW position=",
                    &[
                        (b"", u64::from(r.position) + row as u64),
                        (b" input=", u64::from(input)),
                        (b" target=", u64::from(target)),
                        (b" kept=", u64::from(row < tail.keep as usize)),
                    ],
                );
            }
            for (row, &draft) in drafts.iter().take(tail.generated as usize).enumerate() {
                trace::positions(
                    b"TRACE_DRAFT position=",
                    &[
                        (b"", end as u64 + row as u64 + 1),
                        (b" token=", u64::from(draft)),
                    ],
                );
            }
        }
    }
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
    frame.release_saved(r.bank as u32);
    frame.published(r.bank as u32);
    trace_commit(frame, r, end);
    out[0] = answer;
    Ok(())
}

fn publish_prefix(
    r: &PromptRound<'_>,
    request: &mut Request<'_>,
    frame: &NativeExecutionFrame<'_>,
    out: &mut [u32],
) -> Result<()> {
    let end = r.position.checked_add(r.rows).ok_or(Error::Capacity)? as usize;
    let tokens = r.inputs.as_ref().ok_or(Error::State)?.tokens;
    let answer = request.prompt[end];
    commit_inputs(r, frame, tokens, r.rows)?;
    request.bank = Some(r.bank);
    request.frontier = end as u32;
    request.draft_count = 0;
    request.drafts_at = end as u32;
    frame.release_saved(r.bank as u32);
    frame.published(r.bank as u32);
    trace_commit(frame, r, end);
    out[0] = answer;
    Ok(())
}

/// The diagnostic trace's Commit line (off by default): the bank's Version
/// position before this Step (`r.position`, which the Commit checked) and
/// after its publication. The public Version view hides a bank still
/// retained for recovery, so this runs only after publication released it.
fn trace_commit(frame: &NativeExecutionFrame<'_>, r: &PromptRound<'_>, end: usize) {
    if !trace::ON {
        return;
    }
    if let Some(version) = frame.version(r.bank as u32) {
        trace::positions(
            b"TRACE_COMMIT before=",
            &[
                (b"", u64::from(r.position)),
                (b" after=", version.position),
                (b" end=", end as u64),
                (b" bank=", r.bank as u64),
            ],
        );
    }
}

fn commit_inputs(
    r: &PromptRound<'_>,
    frame: &NativeExecutionFrame<'_>,
    tokens: &[u32],
    keep: u32,
) -> Result<()> {
    let record = unsafe { frame.version_record(r.bank as u32) }?;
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

