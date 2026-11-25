// SPDX-License-Identifier: MIT
//! Original native Qwen token/causal metadata from known prompts and reserved
//! KV token assignments. No allocator, slot policy, transfer or owner loop.
use super::{Error, Result};
use crate::flash::program;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{Handle, Work};

/// Memory's already-reserved logical tokens in one actual mapped KV pool.
/// The borrowed table and Mappings remain held through every reader's fence.
pub struct KvAssignment<'a> {
    handle: Handle,
    request: u32,
    slots: &'a [u32],
    kv: MappedRange<'a>,
    reservation: &'a modelos_core::memory::KvReservation,
}
impl<'a> KvAssignment<'a> {
    /// Bind the SAME Memory reservation and the KV's one range over every
    /// extent's actual mapped Object generation, in the reservation's order
    /// (`Model::initialize_metadata`); its first extent alone is refused.
    /// This borrows its non-Copy pin; it cannot be released while this view
    /// lives. IDs must be the exact private span emitted by Memory, not caller
    /// integers. Valid Version still depends on the provider's actual fences.
    pub fn from_memory(
        reservation: &'a modelos_core::memory::KvReservation,
        slots: &'a [u32],
        kv: MappedRange<'a>,
    ) -> Result<Self> {
        let mut extents = reservation.extents();
        let mut mapped = program::mappings(kv);
        let held = loop {
            match (extents.next(), mapped.next()) {
                (None, None) => break true,
                (Some(extent), Some(m)) if m.object() == extent => {}
                _ => break false,
            }
        };
        if !held || slots.len() != reservation.capacity() as usize || reservation.writer().is_some()
        {
            return Err(Error::Invalid);
        }
        reservation
            .version()
            .checkpoint()
            .map_err(|_| Error::Invalid)?;
        for (i, &slot) in slots.iter().enumerate() {
            if reservation.slot(i as u32).map_err(|_| Error::Invalid)? != slot {
                return Err(Error::Invalid);
            }
        }
        Ok(Self {
            handle: reservation.handle(),
            request: reservation.request(),
            slots,
            kv,
            reservation,
        })
    }

    /// The exact non-Copy Memory owner, retained through writer retirement.
    pub(crate) fn reservation(&self) -> &'a modelos_core::memory::KvReservation {
        self.reservation
    }
    /// Existing logical reservation, not a generated slot or physical address.
    pub(crate) fn slots(&self) -> &'a [u32] {
        self.slots
    }
    /// Verify identity and full consumed token extent before either serializer.
    pub(crate) fn validate(&self, work: Work, capacity: u64) -> Result<()> {
        self.validate_writer(work, capacity, None)
    }
    fn validate_writer(&self, work: Work, capacity: u64, step: Option<u64>) -> Result<()> {
        let reservation = self.reservation;
        let version = reservation
            .version()
            .checkpoint()
            .map_err(|_| Error::Invalid)?;
        let stale = match step {
            None => reservation.writer().is_some() || version.position != u64::from(work.position),
            Some(step) => {
                step == 0
                    || reservation.writer() != Some(step)
                    || version.position > u64::from(work.position)
            }
        };
        if stale {
            return Err(Error::Invalid);
        }
        let end = work.position.checked_add(work.count).ok_or(Error::Bounds)?;
        if work.count == 0
            || work.handle != self.handle
            || work.request != self.request
            || end as usize > self.slots.len()
            || self.slots[..end as usize]
                .iter()
                .any(|&slot| slot == 0 || u64::from(slot) >= capacity)
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    /// Check writes against another reservation's complete consumed context.
    pub(crate) fn write_conflicts(&self, w: Work, other: &Self, previous: Work) -> Result<bool> {
        if self.kv.mapping().object() != other.kv.mapping().object() {
            return Ok(false);
        }
        let end = w.position.checked_add(w.count).ok_or(Error::Bounds)? as usize;
        let old_end = previous
            .position
            .checked_add(previous.count)
            .ok_or(Error::Bounds)? as usize;
        let mine = self.slots.get(..end).ok_or(Error::Bounds)?;
        let theirs = other.slots.get(..old_end).ok_or(Error::Bounds)?;
        Ok(mine
            .get(w.position as usize..)
            .ok_or(Error::Bounds)?
            .iter()
            .any(|slot| theirs.contains(slot))
            || theirs
                .get(previous.position as usize..)
                .ok_or(Error::Bounds)?
                .iter()
                .any(|slot| mine.contains(slot)))
    }
    /// The KV's one range over every extent's actual MMU-fenced Mapping,
    /// each pinning its Object generation.
    pub fn kv(&self) -> MappedRange<'a> {
        self.kv
    }
    /// Verify each layer's K/V full logical pool lies in this SAME KV, over
    /// every extent it crosses (`program::sub`).
    pub fn contains(&self, address: u64, bytes: u64) -> Result<MappedRange<'a>> {
        let offset = address
            .checked_sub(self.kv.address())
            .ok_or(Error::Invalid)?;
        program::sub(self.kv, offset, bytes)
    }
}

/// Exact dynamic offsets within ONE owner-charged coherent input buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Exact initialized bytes; no Image or context-sized fixed array.
    pub bytes: u64,
    /// Packed query rows and decode-prefix rows.
    pub rows: u32,
    pub decode_rows: u32,
    /// Number of prior-context indices and indptr entries consumed by kernels.
    pub index_count: u32,
    pub indptr_count: u32,
    /// Native 64-bit token IDs, positions, slot IDs and context index array.
    pub ids: u64,
    pub positions: u64,
    pub slots: u64,
    pub indices: u64,
    /// Native u32 causal lengths/indptr and u64 extend query prefix sums.
    pub lengths: u64,
    pub indptr: u64,
    pub qo: u64,
    /// Original sampler's reused multi-CTA counter reset source.
    pub counter_zero: u64,
}
impl Layout {
    /// Size the original ABI from CURRENT normalized Work in compute order.
    /// Decode Requests precede prefill Requests; a decode row has count one.
    pub fn for_work(work: &[Work], decode_rows: u32) -> Result<Self> {
        if work.is_empty() || decode_rows as usize > work.len() {
            return Err(Error::Invalid);
        }
        let mut rows = 0u32;
        let mut indices = 0u32;
        for (i, w) in work.iter().enumerate() {
            if w.count == 0
                || w.handle.generation == 0
                || w.request == 0
                || i < (decode_rows as usize) && w.count != 1
                || work[..i]
                    .iter()
                    .any(|old| old.handle.slot == w.handle.slot || old.request == w.request)
            {
                return Err(Error::Invalid);
            }
            rows = rows.checked_add(w.count).ok_or(Error::Bounds)?;
            indices = indices
                .checked_add(if i < (decode_rows as usize) {
                    w.position.checked_add(1).ok_or(Error::Bounds)?
                } else {
                    w.position
                })
                .ok_or(Error::Bounds)?;
        }
        let requests = u32::try_from(work.len()).map_err(|_| Error::Bounds)?;
        let extend = requests - decode_rows;
        let indptr_count = requests
            .checked_add(1 + u32::from(decode_rows != 0 && extend != 0))
            .ok_or(Error::Bounds)?;
        Self::shape(rows, decode_rows, indices, indptr_count, extend)
    }
    /// Caller-charged upper footprint for this Image's row/Request limits and
    /// one actual private KV pool. It emits no Work, layout or token data.
    pub fn capacity(rows: u32, requests: u32, indices: u32) -> Result<u64> {
        if rows == 0 || requests == 0 {
            return Err(Error::Invalid);
        }
        Ok(Self::shape(
            rows,
            0,
            indices,
            requests.checked_add(2).ok_or(Error::Bounds)?,
            requests,
        )?
        .bytes)
    }
    fn shape(
        rows: u32,
        decode_rows: u32,
        indices: u32,
        indptr_count: u32,
        extend: u32,
    ) -> Result<Self> {
        let mut bytes = 0u64;
        let mut place = |count: u64, width: u64| -> Result<u64> {
            let at = bytes.checked_add(15).ok_or(Error::Bounds)? & !15;
            bytes = at
                .checked_add(count.checked_mul(width).ok_or(Error::Bounds)?)
                .ok_or(Error::Bounds)?;
            Ok(at)
        };
        let ids = place(rows as u64, 8)?;
        let positions = place(rows as u64, 8)?;
        let slots = place(rows as u64, 8)?;
        let lengths = place(rows as u64, 4)?;
        let indptr = place(indptr_count as u64, 4)?;
        let qo = place(extend as u64 + 1, 8)?;
        let counter_zero = place(4096, 1)?;
        // Context grows every decode, while row/request geometry stays fixed.
        // Keep that variable payload last so every operand address, including
        // the counter source, remains stable for the same decode shape.
        let indices_offset = place(indices as u64, 8)?;
        Ok(Self {
            bytes,
            rows,
            decode_rows,
            index_count: indices,
            indptr_count,
            ids,
            positions,
            slots,
            indices: indices_offset,
            lengths,
            indptr,
            qo,
            counter_zero,
        })
    }
}
/// Read-only known-input data. Prompt words are the reserve-owned flat bank,
/// not generated outputs or admission's reusable slice. Engine verifies the
/// full prompt bounds/generation before normalizing Work into these rows.
pub struct Metadata<'a> {
    /// Current rows in original native compute order.
    pub work: &'a [Work],
    /// First rows are decode; phase Decode uses the complete Work length.
    pub decode_rows: u32,
    /// Actual selected Image vocabulary and context.
    pub vocabulary: u32,
    pub context: u32,
    /// Logical capacity of the selected original K/V pool, with zero reserved.
    pub kv_slots: u64,
    /// Reserved prompt storage indexed by handle.slot * prompt_stride.
    pub prompt_words: &'a [u32],
    pub prompt_stride: u32,
    /// Exactly one actual generation-matched KV reservation per Work row group.
    pub assignments: &'a [KvAssignment<'a>],
}
fn word(out: &mut [u8], at: u64, value: u32) {
    let at = at as usize;
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn wide(out: &mut [u8], at: u64, value: u64) {
    let at = at as usize;
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}
impl Metadata<'_> {
    /// Validate the WHOLE batch before changing private output. No transfer or
    /// readiness publication occurs here. GPU split/uneven metadata stays the
    /// original kernel's output, never a CPU heuristic or replacement kernel.
    pub fn write(&self, out: &mut [u8]) -> Result<Layout> {
        self.write_inner(out, None, None)
    }
    /// Prompt continuation after a fenced pass of the same producing Step.
    /// IDs still come from the original retained prompt bank.
    pub fn write_for_step(&self, out: &mut [u8], step: u64) -> Result<Layout> {
        self.write_inner(out, None, Some(step))
    }
    /// Packed known candidate inputs for a speculative window. The existing
    /// reservation, Version and cross-Request alias validation still applies.
    /// Multi-query windows use the extend layout (decode_rows = 0).
    pub fn write_tokens(&self, out: &mut [u8], tokens: &[u32]) -> Result<Layout> {
        self.write_inner(out, Some(tokens), None)
    }
    /// Draft metadata between fenced passes of the same producing Step.
    /// Its existing writer retains the reservation; no Version is published
    /// or writer replaced. The caller retains that Step and its actual fences.
    pub fn write_tokens_for_step(
        &self,
        out: &mut [u8],
        tokens: &[u32],
        step: u64,
    ) -> Result<Layout> {
        self.write_inner(out, Some(tokens), Some(step))
    }
    fn write_inner(
        &self,
        out: &mut [u8],
        tokens: Option<&[u32]>,
        step: Option<u64>,
    ) -> Result<Layout> {
        let l = Layout::for_work(self.work, self.decode_rows)?;
        if usize::try_from(l.bytes).map_or(true, |n| n > out.len())
            || self.vocabulary == 0
            || self.context == 0
            || self.prompt_stride < self.context
            || self.kv_slots < 2
            || self.assignments.len() != self.work.len()
        {
            return Err(Error::Invalid);
        }
        if tokens.is_some_and(|t| {
            self.decode_rows != 0
                || t.len() != l.rows as usize
                || t.iter().any(|&token| token >= self.vocabulary)
        }) {
            return Err(Error::Invalid);
        }
        for (i, (w, a)) in self.work.iter().zip(self.assignments).enumerate() {
            let end = w.position.checked_add(w.count).ok_or(Error::Bounds)?;
            match step {
                Some(step) => a.validate_writer(*w, self.kv_slots, Some(step))?,
                None => a.validate(*w, self.kv_slots)?,
            }
            if end > self.context {
                return Err(Error::Invalid);
            }
            let base = (w.handle.slot as usize)
                .checked_mul(self.prompt_stride as usize)
                .ok_or(Error::Bounds)?;
            if i < (self.decode_rows as usize) {
                if w.token >= self.vocabulary {
                    return Err(Error::Invalid);
                }
            } else if tokens.is_none() {
                let begin = base.checked_add(w.position as usize).ok_or(Error::Bounds)?;
                let stop = base.checked_add(end as usize).ok_or(Error::Bounds)?;
                if self
                    .prompt_words
                    .get(begin..stop)
                    .is_none_or(|tokens| tokens.iter().any(|&t| t >= self.vocabulary))
                {
                    return Err(Error::Invalid);
                }
            }
            // No current writable token may alias ANY prior context or new
            // token of another Request, including different-VA Object aliases.
            for (j, b) in self.assignments[..i].iter().enumerate() {
                if a.write_conflicts(*w, b, self.work[j])? {
                    return Err(Error::Invalid);
                }
            }
        }
        let out = &mut out[..l.bytes as usize];
        out.fill(0);
        let mut row = 0u64;
        let mut index = 0u32;
        let mut extend = 0u32;
        let mut query = 0u64;
        let extend_base = if self.decode_rows != 0 && self.decode_rows as usize != self.work.len() {
            self.decode_rows + 1
        } else {
            0
        };
        for (i, (w, a)) in self.work.iter().zip(self.assignments).enumerate() {
            let decode = i < (self.decode_rows as usize);
            let context = if decode { w.position + 1 } else { w.position };
            let ptr = if decode {
                i as u32
            } else {
                extend_base + extend
            };
            word(out, l.indptr + u64::from(ptr) * 4, index);
            for &slot in &a.slots[..context as usize] {
                wide(out, l.indices + u64::from(index) * 8, u64::from(slot));
                index += 1;
            }
            word(out, l.indptr + u64::from(ptr + 1) * 4, index);
            for p in w.position..w.position + w.count {
                let token = if let Some(tokens) = tokens {
                    tokens[row as usize]
                } else if decode {
                    w.token
                } else {
                    self.prompt_words
                        [w.handle.slot as usize * self.prompt_stride as usize + p as usize]
                };
                wide(out, l.ids + row * 8, u64::from(token));
                wide(out, l.positions + row * 8, u64::from(p));
                wide(out, l.slots + row * 8, u64::from(a.slots[p as usize]));
                word(out, l.lengths + row * 4, p + 1);
                row += 1;
            }
            if !decode {
                query += u64::from(w.count);
                extend += 1;
                wide(out, l.qo + u64::from(extend) * 8, query);
            }
        }
        Ok(l)
    }
}
