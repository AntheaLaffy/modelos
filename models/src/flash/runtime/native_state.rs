// SPDX-License-Identifier: MIT
//! State reset and Commit on the existing Step and Memory transfer path.
use super::*;
use modelos_core::log::trace;
use modelos_core::memory::state::{self, Commit};

impl FlashSlot<'_> {
    /// Invalidate the selected banks and collect every reset before binding compute.
    pub(super) fn native_bank_state(&mut self, r: &PromptRound<'_>, copies: &mut [CopyOperands]) -> Result<usize> {
        let mut copied = 0;
        for group in r.groups.iter().flatten() {
            if let Some(request) = self.requests[group.work.handle.slot as usize].as_mut()
                .filter(|request| request.work.request == group.work.request) {
                request.bank = None;
            }
            if group.reset {
                let frame = self.native_execution;
                // Keep the prefix unpublished through the COPY and compute fences.
                unsafe { frame.version_record(group.bank as u32).write(Version {
                    history: [-1, -1], ..Version::default()
                }) };
                copied += frame.reset_copies(self.model, group.bank as u32, &mut copies[copied..])?;
            }
        }
        Ok(copied)
    }
}

impl FlashSlot<'_> {
    pub(super) fn publish_native_batch(&mut self, out: &mut [u32]) -> Result<()> {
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
        let mut groups = r.groups;
        let mut answers = r.answers;
        let mut drafts = [0; MAX_WINDOW];
        if let Some(tail) = r.native_tail.as_ref() {
            let group = groups[0].as_mut().unwrap();
            group.rows = tail.keep;
            let position = group.work.position;
            let end = (position + tail.keep) as usize;
            let vocab = self.model.image().description().vocab;
            for (i, draft) in drafts.iter_mut().take(tail.generated as usize).enumerate() {
                *draft =
                    unsafe { tail.parts[0].as_ref().ok_or(Error::State)?.output(i as u32) }?.0;
                if *draft >= vocab {
                    note(b"ROLE_FLASH_OUTPUT draft=", &[(b"", i as u64), (b" token=", u64::from(*draft)), (b" position=", u64::from(position))]);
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
                        (b"", u64::from(position)),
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
                                (b"", u64::from(position) + row as u64),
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
        let mut commits = [Commit {
            version: core::ptr::null_mut(),
            tokens: core::ptr::null(),
            keep: 0,
            position: 0,
        }; MAX_REQUESTS];
        let mut count = 0;
        // Validate every device output before any Commit.
        // Released Requests still consume their inputs in the same batch.
        for group in groups.iter().flatten() {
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
            if let Some(request) = self.requests[group.work.handle.slot as usize].as_mut()
                .filter(|request| request.work.request == group.work.request) {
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
