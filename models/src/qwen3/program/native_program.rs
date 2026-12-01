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
    model::graph::{compose, Graph},
};

impl Model<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_native_relocatable<'s>(
        &self,
        graph: &Graph<'_>,
        plan: &native::model::Forward<'_>,
        last_rows: &[u32],
        registry: Registry<'_>,
        storage: &'s mut Storage<'_>,
        upload: InputUpload<'_>,
        relocations: (&'s mut [RelocationSlot], MappedRange<'_>),
        sample: bool,
    ) -> Result<(RecordedProgram<'s>, CopySlot)> {
        let (relocations, readback) = relocations;
        let mut sequence = storage.record(Some(relocations), &[])?;
        let input = sequence.copy(
            upload.source.address(),
            upload.destination.address(),
            upload.bytes,
            None,
        )?;
        let recipe = self.recipe().map_err(|_| gpu::Error::Invalid)?;
        let layers = 0..plan.config.layer_count + 1;
        let segments = if sample { 0b11 } else { 0b01 };
        let rows = plan.config.rows;
        sequence.append(|sequence| compose(graph, plan, layers, segments, rows, 0, gpu::Error::from, |op, layer, _, o| {
            plan.lower(&recipe, last_rows, sample, op, layer, o, &mut |op| match op {
                native::model::Op::Kernel(call) => {
                    let entry = registry.find(|s| s.role == call.role)?;
                    // A model-shaped original kernel declares its launch
                    // resource requirement in the Image; older records omit
                    // the hint (0) and keep the recipe's shared bytes.
                    let shared = match entry.source().dynamic_shared {
                        0 => call.shared,
                        shared => shared,
                    };
                    entry.launch(sequence, call.parameters, call.grid, call.block, shared, None)?;
                    if call.role == b"argmax" {
                        let bytes = u64::from(plan.config.outputs) * 8;
                        sequence.readback_argument(native::model::ARGMAX_OUTPUT_OFFSET, readback, bytes)?;
                    }
                    Ok(())
                }
                native::model::Op::Copy { source, destination, bytes } => {
                    sequence.copy(source, destination, bytes, None).map(|_| ())
                }
            })
        }))?;
        Ok((sequence.finish_template()?, input))
    }
}
