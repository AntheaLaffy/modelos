// SPDX-License-Identifier: MIT
//! State reset and Commit on the existing Step and Memory transfer path.
use super::*;
use modelos_core::log::trace;
use modelos_core::memory::state::{self, Commit};

impl FlashSlot<'_> {
    pub(in crate::flash::runtime) fn publish_native_batch(&mut self, proof: &CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        let r = self.native.as_ref().ok_or(Error::State)?;
        let targets = r
            .window
            .map(|window| unsafe { window.target_tokens(self.model.image().description().vocab) })
            .transpose()?
            .unwrap_or(&[]);
        let tokens = r.inputs.tokens();
        let groups = r.groups.iter().map(|group|
            (group, r.native_tail.as_ref().map_or(group.rows, |tail| tail.keep)));
        let mut drafts = [0; MAX_WINDOW];
        if let Some(tail) = r.native_tail.as_ref() {
            let group = r.groups[0];
            let position = group.work.position;
            let end = (position + tail.keep) as usize;
            let vocab = self.model.image().description().vocab;
            for (i, draft) in drafts.iter_mut().take(tail.generated as usize).enumerate() {
                *draft =
                    unsafe { tail.parts[0].as_ref().ok_or(Error::State)?.output(i as u32) };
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
                        (b" rows=", u64::from(r.inputs.rows())),
                        (b" keep=", u64::from(tail.keep)),
                        (b" known=", u64::from(tail.known)),
                        (b" generated=", u64::from(tail.generated)),
                        (b" lookup=", u64::from(tail.lookup.is_some())),
                        (b" matched=", tail.lookup.unwrap_or(0) as u64),
                        (b" bank=", u64::from(group.bank.selected())),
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
        // Device outputs are validated above; stage owner-private data with each Commit.
        for (group, keep) in groups.clone() {
            out[count] = group.answer.unwrap_or_else(|| {
                targets[(group.first + if group.known { keep - 1 } else { 0 }) as usize]
            });
            let request = self.requests[group.work.handle.slot as usize].as_mut().unwrap();
            if group.reset { unsafe { request.reservation.initialize_after_fence() }; }
            commits[count] = request.reservation.commit_item(proof,
                unsafe { core::slice::from_raw_parts(tokens[group.first as usize..].as_ptr().cast(), keep as usize) }, keep);
            let end = (group.work.position + keep) as usize;
            if !group.known {
                request.prompt[group.work.position as usize + 1..=end].copy_from_slice(
                    &targets[group.first as usize..(group.first + keep) as usize],
                );
            } else if group.answer.is_none() {
                request.prompt[end] = out[count];
            }
            request.drafts = drafts;
            request.draft_count = r
                .native_tail
                .as_ref()
                .map_or(0, |tail| tail.generated as usize);
            request.drafts_at = end as u32;
            count += 1;
        }
        unsafe { state::commit_batch(commits.as_ptr(), count as u32) };
        if trace::ON {
            for (group, keep) in groups {
                let version = self.requests[group.work.handle.slot as usize].as_ref().unwrap().reservation.version();
                trace::positions(
                    b"TRACE_COMMIT before=",
                    &[
                        (b"", u64::from(group.work.position)),
                        (b" after=", version.position),
                        (b" end=", u64::from(group.work.position + keep)),
                        (b" bank=", u64::from(group.bank.selected())),
                    ],
                );
            }
        }
        Ok(())
    }
}
