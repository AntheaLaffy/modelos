// SPDX-License-Identifier: MIT
//! Captured windows produce the same recording as composition; the caller
//! retains, binds and retires it with the existing slot and Step.
use super::*;
use modelos_core::gpu::{self, program::Sequence};

impl Model<'_> {
    pub(in crate::flash) fn record_captured(
        &self,
        template: modelos_core::image::GraphTemplate<'_>,
        window: &NativeWindowFrame<'_>,
        registry: Registry<'_>,
        operands: &[&Mapping],
        sequence: &mut Sequence<'_>,
    ) -> gpu::Result<()> {
        use crate::flash::vocabulary as V;
        let roles = self.live().roles;
        let rows = u64::from(window.inputs().rows());
        for (role, source, bytes) in [(roles.tok, V::NATIVE_WINDOW_TOKENS, rows * 4),
            (roles.step, V::NATIVE_WINDOW_STEPS, rows * 16)] {
            let source = window.inputs().live(source).map_err(|_| gpu::Error::Invalid)?.unwrap().head(bytes);
            super::super::program::copy_range(source,
                modelos_core::image::retained_range(operands, role.va, bytes)
                    .map_err(|_| gpu::Error::Invalid)?, sequence)?;
        }
        let positions = window.inputs().live(V::NATIVE_WINDOW_POSITIONS)
            .map_err(|_| gpu::Error::Invalid)?.unwrap();
        let g = self.geometry();
        let width = u64::from(g.heads + g.kv_heads + g.idx_heads) * 4;
        let (source_capacity, target_capacity) = (positions.bytes() / width, roles.pos.bytes / width);
        let mut heads_before = 0;
        for heads in [g.heads, g.kv_heads, g.idx_heads].map(u64::from) {
            if heads != 0 {
                let bytes = rows * heads * 4;
                super::super::program::copy_range(positions.sub(source_capacity * heads_before * 4, bytes),
                    modelos_core::image::retained_range(operands, roles.pos.va + target_capacity * heads_before * 4, bytes)
                        .map_err(|_| gpu::Error::Invalid)?, sequence)?;
            }
            heads_before += heads;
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
