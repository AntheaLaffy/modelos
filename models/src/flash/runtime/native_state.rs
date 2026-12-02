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
        let record = unsafe { frame.version_record(r.bank as u32) };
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
        let version = unsafe { frame.version_record(r.bank as u32).read() };
        version.checkpoint().map_err(|_| Error::State)?;
        // Keep the real saved payload until publication OR a later restore.
        frame.remember(r.bank as u32, version);
        // The body's Program carries PRELUDE, which binds the round's
        // copies; the save copies already ran.
        r.copied = 0;
        if r.window.is_some() {
            return self.native_body(r, nodes);
        }
        self.prompt_body(r, nodes)
    }
}

impl FlashSlot<'_> {
    pub(super) fn publish_native_batch(&mut self, out: &mut [u32]) -> Result<()> {
        use super::native_batch::Group;
        let r = self.native.as_ref().ok_or(Error::State)?;
        let frame = self.native_execution.ok_or(Error::State)?;
        let targets = r
            .window
            .map(|window| unsafe { window.target_tokens(self.model().image().description().vocab) })
            .transpose()?
            .unwrap_or(&[]);
        let tokens = if let Some(window) = r.window {
            window.inputs().tokens()
        } else {
            r.inputs.as_ref().ok_or(Error::State)?.tokens
        };
        let mut groups = r
            .banked
            .as_ref()
            .map_or([None; MAX_REQUESTS], |plan| plan.groups);
        let mut answers = r
            .banked
            .as_ref()
            .map_or([0; MAX_REQUESTS], |plan| plan.answers);
        let mut drafts = [0; MAX_WINDOW];
        if r.banked.is_none() {
            let request = self.request(r.batch[0])?;
            let keep = r.native_tail.as_ref().map_or(r.rows, |tail| tail.keep);
            let known = r.native_tail.as_ref().is_none_or(|tail| tail.known);
            let end = (r.position + keep) as usize;
            if known && end > request.count {
                return Err(Error::State);
            }
            groups[0] = Some(Group {
                work: r.batch[0],
                index: 0,
                request: r.request,
                bank: r.bank,
                first: 0,
                rows: keep,
                known,
                reset: r.reset,
                answer: (known && (r.window.is_none() || end < request.count))
                    .then(|| request.prompt[end]),
            });
            if let Some(tail) = r.native_tail.as_ref() {
                let vocab = self.model().image().description().vocab;
                for (i, draft) in drafts.iter_mut().take(tail.generated as usize).enumerate() {
                    *draft =
                        unsafe { tail.parts[0].as_ref().ok_or(Error::State)?.output(i as u32) }?.0;
                    if *draft >= vocab {
                        return Err(Error::Invalid);
                    }
                }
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
                        for (row, &draft) in drafts.iter().take(tail.generated as usize).enumerate()
                        {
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
            }
        }
        let mut commits = [Commit {
            version: core::ptr::null_mut(),
            tokens: core::ptr::null(),
            keep: 0,
            position: 0,
        }; MAX_REQUESTS];
        let mut count = 0;
        // Validate every device output and resolve live Requests before any Commit.
        // Released Requests still consume their inputs in the same batch.
        for group in groups.iter().flatten() {
            let end = (group.work.position + group.rows) as usize;
            if let Ok(index) = self.slot(group.work) {
                if end >= self.requests[index].as_ref().unwrap().prompt.len() {
                    return Err(Error::Capacity);
                }
            }
            answers[group.index] = group.answer.unwrap_or_else(|| {
                targets[(group.first + if group.known { group.rows - 1 } else { 0 }) as usize]
            });
            commits[count] = Commit {
                version: unsafe { frame.version_record(group.bank as u32) },
                tokens: tokens[group.first as usize..].as_ptr().cast(),
                keep: group.rows,
                position: u64::from(group.work.position),
            };
            count += 1;
        }
        unsafe { state::commit_batch(commits.as_ptr(), count as u32) };
        for group in groups.iter().flatten() {
            let end = (group.work.position + group.rows) as usize;
            frame.history().append(
                group.bank as u32,
                &tokens[group.first as usize..(group.first + group.rows) as usize],
            );
            if let Ok(index) = self.slot(group.work) {
                let request = self.requests[index].as_mut().unwrap();
                if !group.known {
                    request.prompt[group.work.position as usize + 1..=end].copy_from_slice(
                        &targets[group.first as usize..(group.first + group.rows) as usize],
                    );
                } else if group.answer.is_none() {
                    request.prompt[end] = answers[group.index];
                }
                request.bank = Some(group.bank);
                request.drafts = drafts;
                request.draft_count = r
                    .native_tail
                    .as_ref()
                    .map_or(0, |tail| tail.generated as usize);
                request.drafts_at = end as u32;
            }
            frame.release_saved(group.bank as u32);
            frame.published(group.bank as u32);
            // Recovery releases its bank before the public Version is traced.
            if trace::ON {
                if let Some(version) = frame.version(group.bank as u32) {
                    trace::positions(
                        b"TRACE_COMMIT before=",
                        &[
                            (b"", u64::from(group.work.position)),
                            (b" after=", version.position),
                            (b" end=", end as u64),
                            (b" bank=", group.bank as u64),
                        ],
                    );
                }
            }
        }
        out.copy_from_slice(&answers[..out.len()]);
        Ok(())
    }
}
