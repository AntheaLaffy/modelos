// SPDX-License-Identifier: MIT
//! Same-owner native input publication into retained coherent RAM, using the
//! original Models metadata serializer and existing Memory KV reservations.
use super::*;
use qwen3::native::metadata::{KvAssignment, Metadata};

/// Per-round data borrowed through this Instance's accepted Step drainage.
/// This is a payload port, not an input allocator or another execution loop.
pub struct NativeInputs<'a> {
    range: MappedRange<'a>,
    cpu: &'a [UnsafeCell<u8>],
    assignments: &'a [KvAssignment<'a>],
}
impl<'a> NativeInputs<'a> {
    /// Bind the owner's charged coherent buffer and existing KV reservations.
    /// # Safety
    /// cpu is the EXACT SYS-coherent RAM alias of range, initialized and mapped
    /// after the MMU fence. This owner excludes all concurrent CPU/device writes
    /// or moves through the last accepted reader/recovery, including clones of
    /// the typed round. KV assignments satisfy their Memory reservation contract.
    pub unsafe fn after_mapping(
        range: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        assignments: &'a [KvAssignment<'a>],
    ) -> Result<Self> {
        if cpu.is_empty()
            || cpu.len() as u64 > range.bytes()
            || range.address() & 15 != 0
            || assignments.is_empty()
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            range,
            cpu,
            assignments,
        })
    }
    pub(super) fn prepare(
        &self,
        c: &Compiler<'a>,
        forward: &model::Forward<'_>,
        batch: &[Work],
    ) -> Result<model::ForwardConfig> {
        if !c
            .mappings
            .iter()
            .any(|m| core::ptr::eq(*m, self.range.mapping()))
        {
            return Err(Error::Invalid);
        }
        for &m in c.mappings {
            if !core::ptr::eq(m, self.range.mapping())
                && overlap(
                    self.range,
                    MappedRange::new(m, 0, m.bytes()).map_err(|_| Error::Invalid)?,
                )
            {
                return Err(Error::Invalid);
            }
        }
        let storage = c.storage.as_ref().ok_or(Error::State)?;
        for range in [
            storage.descriptors,
            storage.push,
            storage.signal,
            c.readback.range,
            c.inputs.range(),
        ] {
            if overlap(self.range, range) {
                return Err(Error::Invalid);
            }
        }
        for m in c
            .model
            .mappings()
            .chain(c.registry.entries.iter().map(|entry| entry.code()))
            .chain(c.registry.functions.iter().map(|function| function.code()))
        {
            if overlap(
                self.range,
                MappedRange::new(m, 0, m.bytes()).map_err(|_| Error::Invalid)?,
            ) {
                return Err(Error::Invalid);
            }
        }
        let first = self.range.address();
        let stop = first
            .checked_add(self.range.bytes())
            .ok_or(Error::Capacity)?;
        if first
            < storage
                .local
                .address
                .checked_add(storage.local.bytes)
                .ok_or(Error::Capacity)?
            && storage.local.address < stop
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
        for a in self.assignments {
            if a.pool().object() == self.range.mapping().object() {
                return Err(Error::Invalid);
            }
            if !core::ptr::eq(a.pool(), self.assignments[0].pool()) {
                return Err(Error::Invalid);
            }
            if !c.mappings.iter().any(|m| core::ptr::eq(*m, a.pool())) {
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
            assignments: self.assignments,
        };
        // NativeInputs' unsafe admission and Native.current exclude every other
        // writer; no shared reference to these bytes is live while this writes.
        let out = unsafe {
            core::slice::from_raw_parts_mut(
                self.cpu.as_ptr().cast::<u8>().cast_mut(),
                self.cpu.len(),
            )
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
        Ok(bound)
    }
}
