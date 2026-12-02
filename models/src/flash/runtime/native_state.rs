// SPDX-License-Identifier: MIT
//! Native state continuation on the existing open Step and Memory transfer path.
use super::*;
use modelos_core::log::trace;
use modelos_core::memory::state::{self, Commit};

impl<'a> FlashSlot<'a> {
    /// The Step owns each selected bank until Commit rebinds its Request.
    pub(super) fn native_bank_state(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let work = r.banked.as_ref().map_or(r.batch[0], |p| p.groups[p.cursor].unwrap().work);
        if let Ok(index) = self.slot(work) {
            self.requests[index].as_mut().unwrap().bank = None;
        }
        if !r.reset {
            return self.native_state_ready(r, nodes);
        }
        let frame = self.native_execution;
        frame.history().truncate(r.bank as u32, 0);
        unsafe { frame.version_record(r.bank as u32).write(Version::default()) };
        r.reset_at = 0;
        self.native_reset(r, nodes)
    }
    /// Initialize metadata only after every bounded reset COPY has fenced.
    pub(super) fn native_reset(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        r.copied = self.native_execution
            .reset_copies(self.model, r.bank as u32, r.reset_at, &mut r.copies)?;
        if r.copied == 0 {
            unsafe { state::initialize(self.native_execution.version_record(r.bank as u32)) };
            return self.native_state_ready(r, nodes);
        }
        r.reset_at += r.copied;
        r.phase = Phase::NativeReset;
        self.prompt_program(r, nodes)
    }
    fn native_state_ready(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        r.copied = 0;
        if let Some(mut plan) = r.banked {
            plan.cursor += 1;
            if plan.cursor < plan.count {
                plan.select(r, plan.cursor);
                r.banked = Some(plan);
                return self.native_bank_state(r, nodes);
            }
            plan.cursor = 0;
            plan.select(r, 0);
            r.banked = Some(plan);
        }
        if r.window.is_some() {
            self.native_body(r, nodes)
        } else {
            self.prompt_body(r, nodes)
        }
    }
}

impl FlashSlot<'_> {
    pub(super) fn publish_native_batch(&mut self, out: &mut [u32]) -> Result<()> {
        use super::native_batch::Group;
        let r = self.native.as_ref().ok_or(Error::State)?;
        let frame = self.native_execution;
        let targets = r
            .window
            .map(|window| unsafe { window.target_tokens(self.model.image().description().vocab) })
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
                bank: r.bank,
                first: 0,
                rows: keep,
                known,
                reset: r.reset,
                answer: (known && (r.window.is_none() || end < request.count))
                    .then(|| request.prompt[end]),
            });
            if let Some(tail) = r.native_tail.as_ref() {
                let vocab = self.model.image().description().vocab;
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
