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
        sequence.import_captured(template, |sequence| {
            window.captured_outputs(self, registry, operands, sequence)
        })?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "captured_tests.rs"]
mod tests;
