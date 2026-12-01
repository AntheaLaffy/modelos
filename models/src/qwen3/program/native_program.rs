// SPDX-License-Identifier: MIT
//! Original SGLang Qwen calls and copies, one prepared channel Program.
//! Engine still owns placement, upload, readback, cancellation and Commit.
use super::{InputUpload, Model, Registry, Result, Storage};
use crate::qwen3::native;
use modelos_core::{
    gpu::{
        self,
        program::{CopySlot, RecordedProgram, RelocationSlot},
    },
    memory::state::transfer::MappedRange,
};

impl Model<'_> {


    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_native_relocatable<'s>(
        &self,
        plan: &native::model::Forward<'_>,
        last_rows: &[u32],
        registry: Registry<'_>,
        storage: &'s mut Storage<'_>,
        upload: InputUpload<'_>,
        relocations: (&'s mut [RelocationSlot], MappedRange<'_>),
        sample: bool,
    ) -> Result<(RecordedProgram<'s>, CopySlot)> {
        let timing = storage.timing;
        let (relocations, readback) = relocations;
        let mut sequence = storage.record(Some(relocations), &[])?;
        if let Some(timing) = timing {
            sequence.time_interval(timing.range().address())?;
        }
        let input = sequence.copy(
            upload.source.address(),
            upload.destination.address(),
            upload.bytes,
            None,
        )?;
        let mut sink = |op: native::model::Op<'_>| match op {
            native::model::Op::Kernel(call) => {
                let mut found = registry
                    .entries
                    .iter()
                    .filter(|e| e.source().role == call.role.name().as_bytes());
                let entry = found.next().ok_or(gpu::Error::Missing)?;
                // A model-shaped original kernel declares its launch resource
                // requirement in the Image. The legacy factory's byte count
                // only describes its earlier instantiation, not a cap on this
                // kernel. Older records omit the hint (0) and retain that
                // original recipe. ELF, argument and hardware checks stay in
                // the same encoder; no model-size dispatch or new math.
                if found.next().is_some()
                    || entry.resources().parameter_bytes as usize != call.parameters.len()
                {
                    return Err(gpu::Error::Arguments);
                }
                let shared = if entry.source().dynamic_shared != 0 {
                    entry.source().dynamic_shared
                } else {
                    call.shared
                };
                sequence.kernel(
                    entry.resources(),
                    entry.template(),
                    call.parameters,
                    call.grid,
                    call.block,
                    shared,
                    None,
                )?;
                if call.role == native::model::Role::Argmax {
                    sequence.readback_argument(
                        native::tensor::ARGMAX_OUTPUT_OFFSET,
                        readback,
                        u64::from(plan.config.outputs) * 8,
                    )?;
                }
                Ok(())
            }
            native::model::Op::Copy {
                source,
                destination,
                bytes,
            } => {
                sequence.copy(source, destination, bytes, None)?;
                Ok(())
            }
            // No current inference builder emits host writes. They cannot be silently
            // discarded, moved before their dependencies or replaced by device code.
            native::model::Op::Write { .. } => Err(gpu::Error::Unsupported),
        };
        let architecture = self.architecture().map_err(|_| gpu::Error::Invalid)?;
        let recipe = self.recipe().map_err(|_| gpu::Error::Invalid)?;
        if sample {
            plan.build(architecture, &recipe, last_rows, &mut sink)?;
        } else {
            plan.build_hidden(architecture, &recipe, last_rows, &mut sink)?;
        }
        Ok((sequence.finish_template()?, input))
    }
}
