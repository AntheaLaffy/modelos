// SPDX-License-Identifier: MIT
//! Same-owner publication from coherent RAM to mapped GPU operands.
//! Uses the original metadata serializer and Memory KV reservations.
use super::*;
use modelos_core::gpu::program::CopyOperands;
use qwen3::native::metadata::{KvAssignment, Metadata};
/// Per-round data borrowed through this Instance's accepted Step drainage.
/// This is a payload port, not an input allocator or another execution loop.
pub struct NativeInputs<'a> {
    range: MappedRange<'a>,
    /// The KV's one range over every extent (`Model::initialize_metadata`).
    pub(super) kv: MappedRange<'a>,
}
impl<'a> NativeInputs<'a> {
    /// Bind the device metadata destination and the whole KV range.
    /// Each retained Program supplies its own charged coherent source slot.
    pub fn new(range: MappedRange<'a>, kv: MappedRange<'a>) -> Self {
        Self { range, kv }
    }
    /// Serialize the same metadata into an independently charged coherent
    /// source. The Program still copies into this binding's original device
    /// destination, so every kernel operand and metadata ABI stays unchanged.
    pub(super) fn prepare_in(
        &self,
        c: &Compiler<'a>,
        forward: &mut model::Forward<'_>,
        batch: &[Work],
        assignments: &[KvAssignment<'a>],
        source: MappedRange<'a>,
        cpu: &[UnsafeCell<u8>],
    ) -> Result<CopyOperands> {
        let f = &mut forward.config;
        let metadata = Metadata {
            work: batch,
            decode_rows: if f.phase == 1 {
                batch.len() as u32
            } else {
                f.decode_rows
            },
            prompt_words: c.inputs.words(),
            prompt_stride: c.model.facts().sequence,
            assignments: assignments,
        };
        // NativeInputs' unsafe admission and the retained Step exclude every other
        // writer; no shared reference to these bytes is live while this writes.
        let bytes = self.range.bytes().min(cpu.len() as u64) as usize;
        let out =
            unsafe { core::slice::from_raw_parts_mut(cpu.as_ptr().cast::<u8>().cast_mut(), bytes) };
        let layout = metadata.write(out).map_err(|_| Error::Invalid)?;
        f.ids = self.range.address() + layout.ids;
        f.positions = self.range.address() + layout.positions;
        f.slots = self.range.address() + layout.slots;
        f.lengths = self.range.address() + layout.lengths;
        f.indptr = self.range.address() + layout.indptr;
        f.indices = self.range.address() + layout.indices;
        f.qo = self.range.address() + layout.qo;
        f.counter_zero = self.range.address() + layout.counter_zero;
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        Ok(CopyOperands {
            source: source.address(),
            destination: self.range.address(),
            bytes: layout.bytes as u32,
        })
    }
}
