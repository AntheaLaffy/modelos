// SPDX-License-Identifier: MIT
//! Captured windows produce the same recording as composition; the caller
//! retains, binds and retires it with the existing slot and Step.
use super::*;
use modelos_core::gpu::{self, program::Sequence};

impl Model<'_> {
    pub(in crate::flash) fn record_captured(
        &self,
        index: u32,
        window: &NativeWindowFrame<'_>,
        registry: Registry<'_>,
        operands: &[&Mapping],
        sequence: &mut Sequence<'_>,
    ) -> gpu::Result<()> {
        use crate::flash::vocabulary as V;
        let template = self.image().graphs.get(index).map_err(|_| gpu::Error::Invalid)?;
        let roles = self.live().roles;
        for (role, source) in [(roles.tok, V::NATIVE_WINDOW_TOKENS),
            (roles.step, V::NATIVE_WINDOW_STEPS), (roles.pos, V::NATIVE_WINDOW_POSITIONS)] {
            let source = window.inputs().live(source).map_err(|_| gpu::Error::Invalid)?.unwrap();
            super::super::program::copy_range(source,
                modelos_core::image::retained_range(operands, role.va, source.bytes())
                    .map_err(|_| gpu::Error::Invalid)?, sequence)?;
        }
        // The original multi-row Commit consumes this named Live port. Its
        // prefix leaves the raw residual at MtpDrafter::window_R_ (field 15),
        // distinct from the drafter's input allocation (field 16).
        let mut committed = window.self_commits();
        for rank in 0..template.qmds() {
            let Some(q) = (rank..template.qmds()).chain(0..rank)
                .find(|&q| template.rank(q).is_ok_and(|r| r == rank)) else { continue };
            let words = template.qmd(q).map_err(|_| gpu::Error::Invalid)?.words;
            if words[39] == 0 || words[40] & 0xffff == 0 || words[41] & 0xffff == 0 { continue; }
            if !committed {
                let cb0 = (u64::from(words[42]) | (u64::from(words[43] & 0x7ffff) << 32)) << 6;
                let bytes = u64::from(words[43] >> 19) << 4;
                let constants = (|| -> gpu::Result<&[u8]> {
                    let controls = self.image().controls();
                    for index in 0..controls.maps() {
                        let alias = controls.alias(index).map_err(|_| gpu::Error::Invalid)?;
                        let bank = controls.bank(alias.bank).map_err(|_| gpu::Error::Invalid)?;
                        if cb0 < alias.va || cb0 - alias.va >= bank.bytes { continue; }
                        let offset = cb0 - alias.va;
                        for index in bank.first..bank.first + bank.count {
                            let span = controls.initialization(index).map_err(|_| gpu::Error::Invalid)?;
                            if let modelos_core::image::Initialization::Payload(source) = span.source {
                                if offset >= span.offset && offset - span.offset <= span.bytes
                                    && bytes <= span.bytes - (offset - span.offset) {
                                    let at = (source + offset - span.offset) as usize;
                                    return self.image().input().get(at..at + bytes as usize)
                                        .ok_or(gpu::Error::Bounds);
                                }
                            }
                        }
                    }
                    Err(gpu::Error::Missing)
                })()?;
                if constants.chunks_exact(8).any(|v| {
                    let v = u64::from_le_bytes(v.try_into().unwrap());
                    v >= roles.commit.va && v < roles.commit.va + roles.commit.bytes
                }) {
                    window.captured_outputs(self, registry, operands, sequence)?;
                    committed = true;
                }
            }
            let wait = (0..template.waits()).find_map(|i|
                template.wait(i).ok().filter(|w| w.consumer == q));
            if let Some(wait) = wait {
                let flag = unsafe { gpu::program::CoherentFlag::after_prepare(
                    modelos_core::image::retained_range(operands, wait.flag, 4)
                        .map_err(|_| gpu::Error::Invalid)?, wait.value) };
                sequence.wait_external(&flag)?;
            } else {
                sequence.captured(&words, None, None)?;
            }
        }
        if window.self_commits() {
            window.captured_outputs(self, registry, operands, sequence)?;
        } else if !committed {
            return Err(gpu::Error::Missing);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "captured_tests.rs"]
mod tests;
