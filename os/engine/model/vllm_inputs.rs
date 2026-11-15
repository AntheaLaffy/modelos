// SPDX-License-Identifier: MIT
//! The same owner's 8B input preparation. Reuses Models' existing paged FA2
//! serializer and Memory reservations; no second codec, allocator or IO loop.
use super::*;
use core::{
    marker::PhantomData,
    mem::{align_of, size_of},
};
use qwen3::native::{
    metadata::KvAssignment, vllm_attention::Shape, vllm_forward as forward, vllm_metadata as paged,
};

/// Exact charged workspace for wire metadata and temporary CPU views.
/// The page-table stride is the selected original FA2 ABI, not a Request cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VllmInputLayout {
    /// Existing serializer's public GPU payload layout.
    pub wire: paged::Layout,
    /// Entire caller-charged RAM size including CPU-only preparation records.
    pub bytes: usize,
    pages: usize,
    tokens: usize,
    sequences: usize,
    layers: usize,
    layer_count: usize,
}
impl VllmInputLayout {
    /// Size a selected shape and the Image's actual layer count, without allocation.
    pub fn for_shape(shape: Shape, layers: usize) -> Result<Self> {
        if layers == 0 {
            return Err(Error::Invalid);
        }
        let wire = paged::Layout::for_shape(shape).map_err(|_| Error::Invalid)?;
        let mut bytes = wire.bytes as usize;
        fn place<T>(bytes: &mut usize, n: usize) -> Result<usize> {
            let at = bytes
                .checked_add(align_of::<T>() - 1)
                .ok_or(Error::Capacity)?
                & !(align_of::<T>() - 1);
            *bytes = at
                .checked_add(n.checked_mul(size_of::<T>()).ok_or(Error::Capacity)?)
                .ok_or(Error::Capacity)?;
            if *bytes > isize::MAX as usize {
                return Err(Error::Capacity);
            }
            Ok(at)
        }
        let pages = place::<u32>(
            &mut bytes,
            wire.sequences as usize * paged::PAGES_PER_SEQUENCE as usize,
        )?;
        let tokens = place::<u32>(&mut bytes, wire.rows as usize)?;
        let sequences = place::<paged::Sequence<'_>>(&mut bytes, wire.sequences as usize)?;
        let layer_offset = place::<forward::Layer>(&mut bytes, layers)?;
        Ok(Self {
            wire,
            bytes,
            pages,
            tokens,
            sequences,
            layers: layer_offset,
            layer_count: layers,
        })
    }
}
/// An exclusive input frame retained by the SAME Instance/Step owner.
/// Temporary sequences/layers and the GPU wire view use this one charged RAM
/// Object; no heap or fixed layer/Request array is allocated by the runtime.
pub struct VllmInputs<'a> {
    range: MappedRange<'a>,
    cpu: *mut u8,
    layout: VllmInputLayout,
    shape: Shape,
    pool: &'a Mapping,
    _exclusive: PhantomData<&'a mut [u64]>,
}
impl<'a> VllmInputs<'a> {
    /// Bind exact CPU backing for the mapped frame, without producing GPU inputs.
    /// # Safety
    /// words is the actual SYS-coherent RAM alias starting at range. Its Object
    /// and MMU fence are real. This owner excludes ALL other writers/moves
    /// through accepted work/recovery, including other clones of a Round. Memory
    /// reservations retain private/COW writes and initialized prior KV versions.
    pub unsafe fn after_mapping(
        range: MappedRange<'a>,
        words: &'a mut [u64],
        shape: Shape,
        layers: usize,
        pool: &'a Mapping,
    ) -> Result<Self> {
        let layout = VllmInputLayout::for_shape(shape, layers)?;
        if words.as_ptr() as usize
            % align_of::<forward::Layer>().max(align_of::<paged::Sequence<'_>>())
            != 0
            || range.address() & 15 != 0
            || layout.bytes as u64 > range.bytes()
            || words.len().checked_mul(8).is_none_or(|n| n < layout.bytes)
            || pool.bytes() == 0
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            range,
            cpu: words.as_mut_ptr().cast(),
            layout,
            shape,
            pool,
            _exclusive: PhantomData,
        })
    }
    pub(super) fn pool(&self) -> &'a Mapping {
        self.pool
    }
    pub(super) fn prepare(
        &self,
        c: &Compiler<'a>,
        original: &forward::Forward<'_>,
        batch: &[Work],
        assignments: &[KvAssignment<'a>],
    ) -> Result<forward::Forward<'a>> {
        c.validate_input_range(self.range)?;
        let layout = self.layout;
        let wire = layout.wire;
        if batch.len() != wire.sequences as usize
            || original.layers.len() != layout.layer_count
            || original.embedding.rows != wire.rows
            || original
                .layers
                .iter()
                .any(|layer| layer.attention.shape != self.shape)
        {
            return Err(Error::Invalid);
        }
        let facts = c.model.facts();
        if facts.family != 1 {
            return Err(Error::Invalid);
        }
        let blocks = original
            .layers
            .first()
            .ok_or(Error::Invalid)?
            .attention
            .buffers
            .cache_blocks;
        let capacity = u64::from(blocks)
            .checked_mul(u64::from(paged::PAGE_TOKENS))
            .and_then(|n| n.checked_add(1))
            .ok_or(Error::Capacity)?;
        let cache_bytes = (capacity - 1)
            .checked_mul(u64::from(facts.kv_heads))
            .and_then(|n| n.checked_mul(u64::from(facts.head_dim)))
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::Capacity)?;
        let prefill = !matches!(self.shape, Shape::Decode { .. });
        let per = wire.rows / wire.sequences;
        for (i, (w, a)) in batch.iter().zip(assignments).enumerate() {
            a.validate(*w, capacity).map_err(|_| Error::Invalid)?;
            if a.pool().object() == self.range.mapping().object()
                || !core::ptr::eq(a.pool(), assignments[0].pool())
                || !c.mappings.iter().any(|m| core::ptr::eq(*m, a.pool()))
            {
                return Err(Error::Invalid);
            }
            if w.count != per
                || (prefill
                    && !matches!(self.shape, Shape::ChunkedPrefill { .. })
                    && w.position != 0)
            {
                return Err(Error::Invalid);
            }
            let end = w.position.checked_add(w.count).ok_or(Error::Capacity)?;
            if end > facts.sequence || end > paged::PAGE_TOKENS * paged::PAGES_PER_SEQUENCE {
                return Err(Error::Invalid);
            }
            for layer in original.layers {
                if layer.attention.buffers.cache_blocks != blocks {
                    return Err(Error::Invalid);
                }
                a.contains(layer.attention.buffers.cache, cache_bytes)
                    .map_err(|_| Error::Invalid)?;
            }
            let slots = a.slots();
            for p in 0..end {
                let first = slots[(p / paged::PAGE_TOKENS * paged::PAGE_TOKENS) as usize];
                let expected = first
                    .checked_add(p % paged::PAGE_TOKENS)
                    .ok_or(Error::Capacity)?;
                if (first - 1) % paged::PAGE_TOKENS != 0 || slots[p as usize] != expected {
                    return Err(Error::Invalid);
                }
            }
            for (j, old) in assignments[..i].iter().enumerate() {
                if a.write_conflicts(*w, old, batch[j])
                    .map_err(|_| Error::Invalid)?
                {
                    return Err(Error::Invalid);
                }
            }
            if prefill {
                let prompt = c.inputs.prompt(*w)?;
                if prompt
                    .get(w.position as usize..end as usize)
                    .is_none_or(|tokens| tokens.iter().any(|&t| t >= facts.vocab))
                {
                    return Err(Error::Invalid);
                }
            } else if w.token >= facts.vocab {
                return Err(Error::Invalid);
            }
        }
        // Only this owner writes these disjoint CPU-only records. They are
        // completely initialized before creating any typed shared slice.
        let pages = unsafe { self.cpu.add(layout.pages).cast::<u32>() };
        let sequence_ptr = unsafe { self.cpu.add(layout.sequences).cast::<paged::Sequence<'a>>() };
        let tokens = unsafe {
            core::slice::from_raw_parts_mut(
                self.cpu.add(layout.tokens).cast::<u32>(),
                wire.rows as usize,
            )
        };
        for (i, (w, a)) in batch.iter().zip(assignments).enumerate() {
            let end = w.position + w.count;
            let count = end.div_ceil(paged::PAGE_TOKENS) as usize;
            let table = unsafe { pages.add(i * paged::PAGES_PER_SEQUENCE as usize) };
            for p in 0..count {
                unsafe {
                    table.add(p).write(
                        (a.slots()[p * paged::PAGE_TOKENS as usize] - 1) / paged::PAGE_TOKENS,
                    )
                }
            }
            let borrowed: &'a [u32] = unsafe { core::slice::from_raw_parts(table, count) };
            unsafe {
                sequence_ptr.add(i).write(paged::Sequence {
                    token_id: w.token,
                    length: end,
                    pages: borrowed,
                })
            };
            if prefill {
                tokens[i * per as usize..(i + 1) * per as usize]
                    .copy_from_slice(&c.inputs.prompt(*w)?[w.position as usize..end as usize]);
            }
        }
        let sequences =
            unsafe { core::slice::from_raw_parts(sequence_ptr, wire.sequences as usize) };
        let out = unsafe { core::slice::from_raw_parts_mut(self.cpu, wire.bytes as usize) };
        // This is the ONE existing paged serializer. No copy of its encoding,
        // alias validation, zeroing, used-key lengths or shape policy lives here.
        let written = c
            .model
            .paged_metadata(
                self.shape,
                blocks,
                sequences,
                if prefill { tokens } else { &[] },
            )
            .write(out)
            .map_err(|_| Error::Invalid)?;
        if written != wire {
            return Err(Error::Invalid);
        }
        let addr = |offset: u32| self.range.address() + u64::from(offset);
        let layer_ptr = unsafe { self.cpu.add(layout.layers).cast::<forward::Layer>() };
        for (i, old) in original.layers.iter().enumerate() {
            let mut layer = *old;
            layer.slots = addr(wire.slots);
            let b = &mut layer.attention.buffers;
            b.query_cu_lengths = if prefill { addr(wire.query_cu) } else { 0 };
            b.key_cu_lengths = addr(wire.key_cu);
            b.used_key_lengths = addr(wire.used_key);
            b.block_table = addr(wire.block_table);
            unsafe { layer_ptr.add(i).write(layer) };
        }
        let layers: &'a [forward::Layer] =
            unsafe { core::slice::from_raw_parts(layer_ptr, layout.layer_count) };
        let mut embedding = original.embedding;
        embedding.token_ids_i32 = addr(wire.ids);
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        Ok(forward::Forward {
            dimensions: original.dimensions,
            layer_count: original.layer_count,
            embedding,
            layers,
            positions_i64: addr(wire.positions),
            cos_sin: original.cos_sin,
            final_norm: original.final_norm,
        })
    }
}
