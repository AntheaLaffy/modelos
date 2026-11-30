// SPDX-License-Identifier: MIT
//! Same-owner publication from coherent RAM to mapped GPU operands.
//! Uses the original metadata serializer and Memory KV reservations.
use super::*;
use qwen3::{
    native::metadata::{KvAssignment, Metadata},
    program::InputUpload,
};
pub(super) struct PreparedInputs<'a> {
    pub config: model::ForwardConfig,
    pub upload: Option<InputUpload<'a>>,
}

/// Per-round data borrowed through this Instance's accepted Step drainage.
/// This is a payload port, not an input allocator or another execution loop.
pub struct NativeInputs<'a> {
    range: MappedRange<'a>,
    source: MappedRange<'a>,
    cpu: &'a [UnsafeCell<u8>],
    /// The KV's one range over every extent (`Model::initialize_metadata`).
    kv: MappedRange<'a>,
}
impl<'a> NativeInputs<'a> {
    /// Bind the charged coherent source, GPU destination and KV reservations.
    /// # Safety
    /// cpu is the EXACT SYS-coherent RAM alias of source, initialized and mapped
    /// after the MMU fence. This owner excludes all concurrent CPU/device writes
    /// or moves through the last accepted reader/recovery, including clones of
    /// the typed round. A separate destination is initialized by the same
    /// Program's CE dependency before compute, not by this constructor. KV
    /// assignments satisfy their Memory reservation contract.
    pub unsafe fn after_mapping(
        source: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        range: MappedRange<'a>,
        kv: MappedRange<'a>,
    ) -> Result<Self> {
        let coherent =
            core::ptr::eq(source.mapping(), range.mapping()) && source.address() == range.address();
        if cpu.is_empty()
            || cpu.len() as u64 > source.bytes()
            || cpu.len() as u64 > range.bytes()
            || source.address() & 15 != 0
            || !coherent && source.overlaps(range)
            || range.address() & 15 != 0
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            range,
            source,
            cpu,
            kv,
        })
    }
    pub(super) fn source_range(&self) -> MappedRange<'a> {
        self.source
    }
    pub(super) fn range(&self) -> MappedRange<'a> {
        self.range
    }
    pub(super) fn kv(&self) -> MappedRange<'a> {
        self.kv
    }
    pub(super) fn prepare(
        &self,
        c: &Compiler<'a>,
        forward: &model::Forward<'_>,
        batch: &[Work],
        assignments: &[KvAssignment<'a>],
    ) -> Result<PreparedInputs<'a>> {
        self.prepare_in(c, forward, batch, assignments, self.source, self.cpu)
    }

    /// Serialize the same metadata into an independently charged coherent
    /// source. The Program still copies into this binding's original device
    /// destination, so every kernel operand and metadata ABI stays unchanged.
    pub(super) fn prepare_in<'s>(
        &self,
        c: &Compiler<'a>,
        forward: &model::Forward<'_>,
        batch: &[Work],
        assignments: &[KvAssignment<'a>],
        source: MappedRange<'s>,
        cpu: &'s [UnsafeCell<u8>],
    ) -> Result<PreparedInputs<'s>>
    where
        'a: 's,
    {
        c.validate_input_range(self.range)?;
        c.validate_input_range(source)?;
        let coherent = core::ptr::eq(source.mapping(), self.range.mapping())
            && source.address() == self.range.address();
        if cpu.is_empty()
            || cpu.len() as u64 > source.bytes()
            || cpu.len() as u64 > self.range.bytes()
            || source.address() & 15 != 0
            || !coherent && source.overlaps(self.range)
        {
            return Err(Error::Invalid);
        }
        let f = &forward.config;
        let kv_bytes = f
            .kv_slots
            .checked_mul(u64::from(f.kv_heads))
            .and_then(|n| n.checked_mul(u64::from(f.head_dim)))
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Capacity)?;
        for a in assignments {
            // Every extent of the one KV: apart from the input arena, the
            // same for each Request and retained by this Program's operands.
            let kv = a.kv();
            if kv.mappings().any(|m| {
                m.object() == self.range.mapping().object()
                    || m.object() == source.mapping().object()
            }) || !kv.same_bytes(assignments[0].kv())
                || !kv.is_retained_by(c.mappings)
            {
                return Err(Error::Invalid);
            }
            for layer in forward.layers {
                a.contains(layer.k, kv_bytes).map_err(|_| Error::Invalid)?;
                a.contains(layer.v, kv_bytes).map_err(|_| Error::Invalid)?;
            }
        }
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
        // NativeInputs' unsafe admission and Native.current exclude every other
        // writer; no shared reference to these bytes is live while this writes.
        let out = unsafe {
            core::slice::from_raw_parts_mut(cpu.as_ptr().cast::<u8>().cast_mut(), cpu.len())
        };
        let layout = metadata.write(out).map_err(|_| Error::Invalid)?;
        if layout.bytes > self.range.bytes() || layout.rows != f.rows {
            return Err(Error::Invalid);
        }
        let address = |offset: u64| {
            self.range
                .address()
                .checked_add(offset)
                .ok_or(Error::Capacity)
        };
        let mut bound = *f;
        bound.ids = address(layout.ids)?;
        bound.positions = address(layout.positions)?;
        bound.slots = address(layout.slots)?;
        bound.lengths = address(layout.lengths)?;
        bound.indptr = address(layout.indptr)?;
        bound.indices = address(layout.indices)?;
        bound.qo = address(layout.qo)?;
        bound.counter_zero = address(layout.counter_zero)?;
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        let upload = if coherent {
            None
        } else {
            Some(InputUpload {
                source,
                destination: self.range,
                bytes: u32::try_from(layout.bytes).map_err(|_| Error::Capacity)?,
            })
        };
        Ok(PreparedInputs {
            config: bound,
            upload,
        })
    }
}
