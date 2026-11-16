// SPDX-License-Identifier: MIT
//! The same owner's 8B input preparation. Reuses Models' existing paged FA2
//! serializer and Memory reservations; no second codec, allocator or IO loop.
use super::*;
use core::{
    marker::PhantomData,
    mem::{align_of, size_of},
};
use qwen3::native::{
    metadata::KvAssignment, paged_attention::Shape, paged_layers as forward, paged_metadata as paged,
};

/// Exact charged workspace for wire metadata and temporary CPU views.
/// The page-table stride is the selected original FA2 ABI, not a Request cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedInputLayout {
    /// Existing serializer's public GPU payload layout.
    pub wire: paged::Layout,
    /// Entire caller-charged RAM size including CPU-only preparation records.
    pub bytes: usize,
    pages: usize,
    tokens: usize,
    sequences: usize,
    layers: usize,
    layer_count: usize,
    constants: usize,
}
impl PagedInputLayout {
    /// Size a selected shape and the Image's actual layer count, without allocation.
    pub fn for_shape(shape: Shape, layers: usize) -> Result<Self> {
        let wire = paged::Layout::for_shape(shape).map_err(|_| Error::Invalid)?;
        Self::from_wire(wire, layers)
    }
    /// Bound one retained frame by the selected Image envelope. Actual rounds
    /// still pass the original Shape admission and use the existing serializer.
    pub fn capacity(rows: u32, sequences: u32, layers: usize) -> Result<Self> {
        Self::from_wire(paged::Layout::capacity(rows, sequences)
            .map_err(|_| Error::Invalid)?, layers)
    }
    fn from_wire(wire: paged::Layout, layers: usize) -> Result<Self> {
        if layers == 0 { return Err(Error::Invalid); }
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
        // Coherent immutable scale-one operands and reset-zero source. Keep
        // them outside wire bytes and mutable CPU preparation records.
        let constants = bytes.checked_add(15).ok_or(Error::Capacity)? & !15;
        bytes = constants.checked_add(32 + wire.sequences as usize * 8)
            .filter(|n| *n <= isize::MAX as usize).ok_or(Error::Capacity)?;
        Ok(Self {
            wire,
            bytes,
            pages,
            tokens,
            sequences,
            layers: layer_offset,
            layer_count: layers,
            constants,
        })
    }
}
/// An exclusive input frame retained by the SAME Instance/Step owner.
/// Temporary sequences/layers and the GPU wire view use this one charged RAM
/// Object; no heap or fixed layer/Request array is allocated by the runtime.
pub struct PagedInputs<'a> {
    range: MappedRange<'a>,
    cpu: *mut u8,
    layout: PagedInputLayout,
    shape: Option<Shape>,
    pool: &'a Mapping,
    _exclusive: PhantomData<&'a mut [u64]>,
}
impl<'a> PagedInputs<'a> {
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
        let layout = PagedInputLayout::for_shape(shape, layers)?;
        Self::bind(range, words, layout, Some(shape), pool)
    }
    /// Bind one original serializer frame for successive idle-owner rounds.
    /// # Safety
    /// The same exclusive coherent-alias, real-MMU-fence and retained Object
    /// contract as after_mapping applies to its complete Image-sized capacity.
    pub unsafe fn after_mapping_capacity(
        range: MappedRange<'a>, words: &'a mut [u64], rows: u32, sequences: u32,
        layers: usize, pool: &'a Mapping,
    ) -> Result<Self> {
        let layout = PagedInputLayout::capacity(rows, sequences, layers)?;
        Self::bind(range, words, layout, None, pool)
    }
    unsafe fn bind(
        range: MappedRange<'a>, words: &'a mut [u64], layout: PagedInputLayout,
        shape: Option<Shape>, pool: &'a Mapping,
    ) -> Result<Self> {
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
        let cpu = words.as_mut_ptr().cast::<u8>();
        if shape.is_none() {
            // Automatic activation initializes these immutable operands once.
            // Explicit fixed-shape producers keep their no-write bind contract.
            core::ptr::write_bytes(cpu.add(layout.constants), 0, layout.bytes - layout.constants);
            cpu.add(layout.constants).cast::<f32>().write(1.0);
            cpu.add(layout.constants + 16).cast::<f32>().write(1.0);
        }
        Ok(Self {
            range,
            cpu,
            layout,
            shape,
            pool,
            _exclusive: PhantomData,
        })
    }
    pub(super) fn range(&self) -> MappedRange<'a> { self.range }
    pub(super) fn automatic(&self) -> bool { self.shape.is_none() }
    pub(super) fn scales(&self) -> (u64, u64) {
        let base = self.range.address() + self.layout.constants as u64;
        (base, base + 16)
    }
    pub(super) fn counter_zero(&self) -> u64 {
        self.range.address() + self.layout.constants as u64 + 32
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
        let shape = original.layers.first().ok_or(Error::Invalid)?.attention.shape;
        let wire = paged::Layout::for_shape(shape).map_err(|_| Error::Invalid)?;
        if self.shape.is_some_and(|fixed| fixed != shape)
            || wire.rows > layout.wire.rows || wire.sequences > layout.wire.sequences
            || wire.bytes > layout.wire.bytes
            || batch.len() != wire.sequences as usize
            || original.layers.len() != layout.layer_count
            || original.embedding.rows != wire.rows
            || original.layers.iter().any(|layer| layer.attention.shape != shape)
        { return Err(Error::Invalid); }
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
        let prefill = !matches!(shape, Shape::Decode { .. });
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
                    && !matches!(shape, Shape::ChunkedPrefill { .. })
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
                shape,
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
