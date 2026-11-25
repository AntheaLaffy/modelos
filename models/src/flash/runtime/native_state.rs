// SPDX-License-Identifier: MIT
//! Native state continuation on the existing open Step and Memory transfer path.
use super::*;
use modelos_core::log::trace;
use modelos_core::memory::state::{self, transfer::Direction, Commit};

/// Inputs selected by the existing between-Step tables; no borrowed scratch.
pub(in crate::flash::runtime) struct NativeWindowPlan {
    pub(super) tokens: [u32; MAX_WINDOW],
    pub(super) rows: usize,
    pub(super) drafts: u32,
    pub(super) lookup: Option<usize>,
}

impl<'a> FlashSlot<'a> {
    pub(in crate::flash::runtime) fn native_window_plan(
        &self,
        batch: &[Work],
    ) -> Result<Option<NativeWindowPlan>> {
        if batch.len() != 1
            || self.requests.iter().flatten().count() != 1
            || self.planned == modelos_core::engine::policy::StepRound::Slots
            || self.composition.is_none()
            || self.resident.is_none()
            || self.cpu.is_none()
            || self.filler.is_none()
        {
            return Ok(None);
        }
        let Some(frame) = self.native_execution.as_ref() else {
            return Ok(None);
        };
        let work = batch[0];
        let index = self.slot(work)?;
        let request = self.requests[index].as_ref().ok_or(Error::State)?;
        // A window may already have supplied this Work's answer. Let the
        // existing held CPU Op return it without changing any state/version.
        if work.position != request.frontier || request.packet_cursor != 0 || work.count == 0 {
            return Ok(None);
        }
        let bank = request.bank.unwrap_or(0);
        if self.state_bank(bank).is_none() {
            return Ok(None);
        }
        if request.bank.is_some() {
            let version = frame
                .saved_for(bank as u32)
                .map(|s| s.version)
                .or_else(|| frame.version(bank as u32));
            if version.is_none_or(|v| v.position != u64::from(work.position)) {
                return Ok(None);
            }
        } else if work.position != 0 {
            return Ok(None);
        }
        let capacity = frame
            .layout()
            .window
            .capacity
            .min(self.model().live().max_tokens)
            .min(MAX_WINDOW as u32) as usize;
        let mut plan = NativeWindowPlan {
            tokens: [0; MAX_WINDOW],
            rows: 1,
            drafts: 0,
            lookup: None,
        };
        let start = work.position as usize;
        if start < request.count {
            let rows = work.count as usize;
            let end = start.checked_add(rows).ok_or(Error::Capacity)?;
            if rows > capacity || end > request.count {
                return Ok(None);
            }
            plan.tokens[..rows].copy_from_slice(&request.prompt[start..end]);
            plan.rows = rows;
        } else {
            plan.tokens[0] = *request.prompt.get(start).ok_or(Error::Capacity)?;
            let context = self.model().image().description().context;
            if u64::from(work.position) + 2 * MAX_WINDOW as u64 <= context {
                let drafts = self.model().live().draft.max_drafts as usize;
                if drafts >= capacity
                    || drafts > frame.layout().mtp.map_or(0, |mtp| mtp.outputs) as usize
                {
                    return Err(Error::Invalid);
                }
                plan.drafts = drafts as u32;
                if request.draft_count == drafts && request.drafts_at == work.position {
                    plan.tokens[1..=drafts].copy_from_slice(&request.drafts[..drafts]);
                    plan.rows += drafts;
                }
                if let Some(lookup) = self
                    .lookup
                    .filter(|l| l.request == index && l.at == work.position && l.count < capacity)
                {
                    plan.tokens[1..=lookup.count].copy_from_slice(&lookup.tokens[..lookup.count]);
                    plan.rows = 1 + lookup.count;
                    plan.lookup = Some(lookup.matched);
                }
            }
        }
        Ok(Some(plan))
    }
    pub(in crate::flash::runtime) fn prepare_native_plan(
        &mut self,
        plan: NativeWindowPlan,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        // Activation owns these mapped frames through the Step and any abort
        // recovery; this entry runs only between their drained consumers.
        let started = now_ns();
        let count = unsafe {
            self.prepare_owned_native_window(
                &plan.tokens[..plan.rows],
                plan.drafts,
                batch,
                serial,
                nodes,
            )
        }?;
        let tail = self
            .native
            .as_mut()
            .ok_or(Error::State)?
            .native_tail
            .as_mut()
            .ok_or(Error::State)?;
        tail.lookup = plan.lookup;
        tail.started = started;
        self.lookup = None;
        Ok(count)
    }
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
        if self.native.is_some()
            || self.round.is_some()
            || self.program.is_some()
            || self.restore_needed.is_some()
        {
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
            let version = match frame.saved_for(bank as u32) {
                Some(saved) => saved.version,
                None => frame.version(bank as u32).ok_or(Error::State)?,
            };
            if version.position != u64::from(work.position) {
                return Err(Error::Stale);
            }
        } else if work.position != 0 {
            return Err(Error::State);
        }
        self.conversation_writing(request, bank, work.position)?;
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
        let window = frame.window(self.model(), tokens, work.position, tokens.len() == 1, true)?;
        // Catch up accepted rows even when this plan asks for no new drafts.
        let mtp = frame.mtp(self.model(), Work { count: 1, ..work })?;
        self.prepare_native_window_inner(window, mtp, drafts, batch, serial, nodes, true)
    }
    /// Untracked capture/standalone ports cannot reuse a bank needing restore.
    /// Admission withdraws conversation keys before these unversioned writes.
    pub(in crate::flash::runtime) fn native_untracked(&mut self) -> Result<()> {
        if self.restore_needed.is_some() {
            return Err(Error::State);
        }
        if let Some(frame) = self.native_execution.as_ref() {
            frame.untracked()?;
        }
        self.invalidate_conversation();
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
    pub(super) fn native_state_prelude(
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
            if self.model().native_state().is_some() {
                r.reset_at = 0;
                return self.native_reset(r, nodes);
            }
            self.round_copies(None, &[r.bank], &mut r.copies)?
        } else {
            0
        };
        r.phase = Phase::Prelude;
        self.prompt_program(r, 1 << S::PRELUDE, &[], nodes)
    }
    pub(super) fn native_reset(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let state = self.model().native_state().ok_or(Error::State)?;
        r.copied = state.reset_copies_from(r.bank as u32, r.reset_at, &mut r.copies)?;
        r.reset_at += r.copied;
        if r.reset_at < state.reset_copy_count() {
            r.phase = Phase::NativeReset;
            self.prompt_program(r, 0, &[], nodes)
        } else {
            r.phase = Phase::Prelude;
            self.prompt_program(r, 1 << S::PRELUDE, &[], nodes)
        }
    }
    pub(in crate::flash::runtime) fn native_restored(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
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
        if r.banked.is_some() {
            return self.native_batch_saved(r, nodes);
        }
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
        let version = unsafe { frame.version_record(r.bank as u32)?.read() };
        version.checkpoint().map_err(|_| Error::State)?;
        // Keep the real saved payload until publication OR a later restore.
        frame.remember(r.bank as u32, version)?;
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
    request: &mut Request<'_>,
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
    let saved = frame.saved_for(r.bank as u32).ok_or(Error::State)?;
    let end = r.position.checked_add(tail.keep).ok_or(Error::Capacity)? as usize;
    if saved.bank as usize != r.bank
        || saved.version.position != u64::from(r.position)
        || tail.keep == 0
        || tail.keep > r.rows
        || end >= request.prompt.len()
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
    let saved = frame.saved_for(r.bank as u32).ok_or(Error::State)?;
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

/// Project with the same Memory Commit over an immutable copy of the actual
/// pre-body Version, after all physical Commit/MTP producers fenced. The bank
/// itself remains unpublished until the whole Step succeeds.
pub(super) fn projected(r: &PromptRound<'_>, frame: &NativeExecutionFrame<'_>) -> Result<Version> {
    let saved = frame.saved_for(r.bank as u32).ok_or(Error::State)?;
    if saved.bank as usize != r.bank
        || saved.version.position != u64::from(r.position)
        || unsafe { frame.version_record(saved.bank)?.read() } != saved.version
    {
        return Err(Error::Stale);
    }
    let (tokens, keep) = if let Some(window) = r.window {
        (
            window.inputs().tokens(),
            r.native_tail.as_ref().ok_or(Error::State)?.keep,
        )
    } else {
        (r.inputs.as_ref().ok_or(Error::State)?.tokens, r.rows)
    };
    let mut version = saved.version;
    let item = Commit {
        version: &mut version,
        tokens: tokens.as_ptr().cast(),
        rows: r.rows,
        keep,
        position: u64::from(r.position),
    };
    if tokens.len() != r.rows as usize || unsafe { state::commit_batch(&item, 1) } != 0 {
        return Err(Error::Invalid);
    }
    Ok(version)
}
