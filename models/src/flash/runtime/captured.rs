// SPDX-License-Identifier: MIT
//! Original window captures use the same row owner, workers and retained cache.
use super::*;
use crate::flash::vocabulary as V;
use modelos_core::gpu::{self, program::CoherentFlag};

impl<'a> FlashSlot<'a> {
    pub(super) fn captured_window<'p>(
        &self,
        r: &PromptRound<'_>,
        index: u32,
        storage: &mut Option<Storage<'p>>,
        key: Key,
        copied: &CoherentFlag<'_>,
    ) -> gpu::Result<Compiled<'p, 'a>>
    where
        'a: 'p,
    {
        let model = self.model();
        let template = model
            .image()
            .graphs
            .get(index)
            .map_err(|_| gpu::Error::Invalid)?;
        let window = r.window.unwrap();
        let roles = model.live().roles;
        let targets = window
            .live(Stage::Head { verdict: false }, 0, V::NATIVE_TARGET_IDS)
            .map_err(|_| gpu::Error::Invalid)?
            .unwrap();
        let mut launches = (0..template.qmds())
            .map(|q| {
                Ok((
                    template.rank(q).map_err(|_| gpu::Error::Invalid)?,
                    template.qmd(q).map_err(|_| gpu::Error::Invalid)?.words,
                ))
            })
            .collect::<gpu::Result<Vec<_>>>()?;
        launches.sort_by_key(|(rank, _)| *rank);
        model.record_sequence(storage, key, |sequence| {
            sequence.wait_external(copied)?;
            for (role, destination) in [
                (V::NATIVE_WINDOW_TOKENS, roles.tok),
                (V::NATIVE_WINDOW_STEPS, roles.step),
                (V::NATIVE_WINDOW_POSITIONS, roles.pos),
            ] {
                let source = window
                    .inputs()
                    .live(role)
                    .map_err(|_| gpu::Error::Invalid)?
                    .unwrap();
                sequence.copy(
                    source.address(),
                    destination.va,
                    source.bytes() as u32,
                    None,
                )?;
            }
            let mut met = window.self_commits();
            for (_, words) in &launches {
                if words[39] == 0 || words[40] & 0xffff == 0 || words[41] & 0xffff == 0 {
                    continue;
                }
                if !met {
                    let cb = (u64::from(words[42]) << 6) | (u64::from(words[43] & 0x7ffff) << 38);
                    let bytes = u64::from(words[43] >> 19) << 4;
                    let image = model.image();
                    let mut commit = false;
                    for tensors in [image.controls(), &image.tensors] {
                        for b in 0..tensors.banks() {
                            let bank = tensors.bank(b).map_err(|_| gpu::Error::Invalid)?;
                            for alias in bank.alias..bank.alias + bank.aliases {
                                let base =
                                    tensors.alias(alias).map_err(|_| gpu::Error::Invalid)?.va;
                                if cb < base || cb - base >= bank.bytes {
                                    continue;
                                }
                                let offset = cb - base;
                                for i in bank.first..bank.first + bank.count {
                                    let span = tensors.span(i).map_err(|_| gpu::Error::Invalid)?;
                                    if span.kind != 1
                                        || offset < span.offset
                                        || offset + bytes > span.offset + span.bytes
                                    {
                                        continue;
                                    }
                                    let start = (span.source + offset - span.offset) as usize;
                                    let constants = image
                                        .input()
                                        .get(start..start + bytes as usize)
                                        .ok_or(gpu::Error::Bounds)?;
                                    commit |= constants.chunks_exact(8).any(|raw| {
                                        u64::from_le_bytes(raw.try_into().unwrap())
                                            == roles.commit.va
                                    });
                                }
                            }
                        }
                    }
                    if commit {
                        let [head, verdict] = unsafe { window.verdict_flags() }?;
                        sequence.copy(roles.out.va, targets.0, r.rows * 4, Some(&head))?;
                        sequence.wait_external(&verdict)?;
                        let commit = window
                            .live(Stage::Commit { banked: false }, 0, V::NATIVE_COMMIT_HOST)
                            .map_err(|_| gpu::Error::Invalid)?
                            .unwrap();
                        sequence.copy(commit.0, roles.commit.va, (r.rows + 2) * 4, None)?;
                        met = true;
                    }
                }
                sequence.captured(words, None, None)?;
            }
            if !met {
                return Err(gpu::Error::Missing);
            }
            if window.self_commits() {
                sequence.copy(roles.out.va, targets.0, r.rows * 4, None)?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
#[path = "../../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[cfg(test)]
#[path = "captured_tests.rs"]
mod tests;
