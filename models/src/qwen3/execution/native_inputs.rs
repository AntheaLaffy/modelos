// SPDX-License-Identifier: MIT
//! Same-owner publication from coherent RAM to mapped GPU operands.
//! Uses the original metadata serializer and Memory KV reservations.
use super::*;
use qwen3::{
    native::metadata::{KvAssignment, Metadata},
    program::InputUpload,
};
/// Per-round data borrowed through this Instance's accepted Step drainage.
/// This is a payload port, not an input allocator or another execution loop.
pub struct NativeInputs<'a> {
    range: MappedRange<'a>,
    /// The KV's one range over every extent (`Model::initialize_metadata`).
    kv: MappedRange<'a>,
}
impl<'a> NativeInputs<'a> {
    /// Bind the device metadata destination and the whole KV range.
    /// Each retained Program supplies its own charged coherent source slot.
    pub fn new(range: MappedRange<'a>, kv: MappedRange<'a>) -> Self {
        Self { range, kv }
    }

    pub(super) fn kv(&self) -> MappedRange<'a> {
        self.kv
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
    ) -> Result<InputUpload<'a>> {
        let f = &mut forward.config;
        let metadata = Metadata {
            work: batch,
            decode_rows: if f.phase == 1 {
                u32::try_from(batch.len()).map_err(|_| Error::Capacity)?
            } else {
                f.decode_rows
            },
            vocabulary: c.model.facts().vocab,
            context: c.model.facts().sequence,
            kv_slots: f.kv_slots,
            prompt_words: c.inputs.words(),
            prompt_stride: c.model.facts().sequence,
            assignments: assignments,
        };
        // NativeInputs' unsafe admission and the retained Step exclude every other
        // writer; no shared reference to these bytes is live while this writes.
        let bytes = self.range.bytes().min(cpu.len() as u64) as usize;
        let out = unsafe {
            core::slice::from_raw_parts_mut(cpu.as_ptr().cast::<u8>().cast_mut(), bytes)
        };
        let layout = metadata.write(out).map_err(|_| Error::Invalid)?;
        let address = |offset: u64| {
            self.range
                .address()
                .checked_add(offset)
                .ok_or(Error::Capacity)
        };
        f.ids = address(layout.ids)?;
        f.positions = address(layout.positions)?;
        f.slots = address(layout.slots)?;
        f.lengths = address(layout.lengths)?;
        f.indptr = address(layout.indptr)?;
        f.indices = address(layout.indices)?;
        f.qo = address(layout.qo)?;
        f.counter_zero = address(layout.counter_zero)?;
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        Ok(InputUpload {
            source,
            destination: self.range,
            bytes: u32::try_from(layout.bytes).map_err(|_| Error::Capacity)?,
        })
    }
}
