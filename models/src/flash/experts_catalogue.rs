// SPDX-License-Identifier: MIT
//! Per-layer Expert declarations bound to the activated Image source catalogue.
use super::alloc::vec::Vec;
use modelos_core::image::record;
use core::mem::size_of;
use modelos_core::{model::CachePart, Error, Result};
#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    magic: [u8; 8],
    version: u32,
    header: u32,
    bytes: u64,
    layers: u32,
    experts: u32,
    formats: u32,
    pcie: u32,
    initial: u32,
    keys: u32,
    ple: [u8; 16],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Format {
    pub n: u32,
    pub ff: u32,
    pub gu_type: u32,
    pub down_type: u32,
    pub gu_row: u64,
    pub down_row: u64,
    pub up: u64,
    pub down: u64,
    pub tail: u64,
    pub bytes: u64,
    pub act: u64,
    pub hidden: u64,
    pub hadamard: u32,
    _reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Initial {
    pub flags: u32,
    pub ram_allocation: u32,
    pub gpu_allocation: u32,
    pub slot: i32,
    pub ram_offset: u64,
    pub gpu_offset: u64,
    pub gpu_va: u64,
    pub ram_gpu_va: u64,
    pub last_used: u64,
    pub bytes: u64,
    pub cpu: u64,
    _reserved: u64,
    pub readers: u32,
    pub moving: u32,
    pub preferred: u32,
    pub observed: u32,
}
pub struct Experts<'a> {
    data: &'a [u8],
    header: Header,
    layers: Vec<(Format, [CachePart; 3])>,
}
impl<'a> Experts<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let h: Header = unsafe { record(data, 0) }?;
        if h.magic != *b"MOSEXPR1"
            || h.version != 2
            || h.header as usize != size_of::<Header>()
            || h.bytes != data.len() as u64
        {
            return Err(Error::Invalid);
        }
        let layers = u64::from(h.layers);
        for (offset, count, width) in [
            (h.formats, layers, size_of::<Format>() as u64),
            (h.pcie, layers, 4),
            (h.initial, layers * u64::from(h.experts), size_of::<Initial>() as u64),
            (h.keys, layers, 48),
        ] {
            let end = u64::from(offset)
                .checked_add(count.checked_mul(width).ok_or(Error::Invalid)?)
                .ok_or(Error::Invalid)?;
            data.get(offset as usize..usize::try_from(end).map_err(|_| Error::Invalid)?)
                .ok_or(Error::Invalid)?;
        }
        let layers = (0..h.layers).map(|layer| {
            let format = unsafe { record(data,
                u64::from(h.formats) + u64::from(layer) * size_of::<Format>() as u64,
            ) }?;
            Ok((format, [CachePart::default(); 3]))
        }).collect::<Result<_>>()?;
        Ok(Experts { data, header: h, layers })
    }
    /// Cold native Images declare no cache placement or completed fill.
    pub fn disk_initialization(&self) -> bool {
        (0..self.layers()).all(|layer| {
            (0..self.experts()).all(|expert| self.initial(layer, expert).unwrap().flags == 0)
        })
    }
    /// Actual captured slots or unfilled disk candidates, never fill proof.
    pub fn cache_slots(&self, out: &mut [u32]) -> Result<u32> {
        out.fill(u32::MAX);
        let mut named = 0;
        for layer in 0..self.layers() {
            for expert in 0..self.experts() {
                let initial = self.initial(layer, expert)?;
                let slot = if initial.flags == 0 {
                    initial.preferred.checked_sub(1)
                } else {
                    u32::try_from(initial.slot).ok()
                };
                if let Some(slot) = slot {
                    if let Some(cell) = out.get_mut(slot as usize) {
                        *cell = layer * self.experts() + expert;
                        named = named.max(slot + 1);
                    }
                }
            }
        }
        Ok(named)
    }
    pub fn layers(&self) -> u32 {
        self.header.layers
    }
    pub fn experts(&self) -> u32 {
        self.header.experts
    }
    /// Strata's ranked RAM complement excludes the cache's actually filled
    /// keys, independently of the candidate placement in `Initial`.
    /// The caller provides the whole grid so a GPU candidate limit cannot
    /// truncate the colder ranked entries. This selects keys only: their
    /// byte budget, reads and landed/kept state remain with the tier owner.
    pub fn profile_complement(&self, resident: &[u32], out: &mut [u32]) -> Result<u32> {
        let keys = usize::try_from(u64::from(self.layers()) * u64::from(self.experts()))
            .map_err(|_| Error::Capacity)?;
        let ranked = out.get_mut(..keys).ok_or(Error::Capacity)?;
        ranked.fill(u32::MAX);
        for layer in 0..self.layers() {
            for expert in 0..self.experts() {
                let rank = self.initial(layer, expert)?.preferred;
                if let Some(index) = rank.checked_sub(1).and_then(|r| usize::try_from(r).ok()) {
                    if let Some(slot) = ranked.get_mut(index) {
                        *slot = layer * self.experts() + expert;
                    }
                }
            }
        }
        let ranked = ranked.iter().take_while(|&&entry| entry != u32::MAX).count();
        let mut kept = 0;
        for index in 0..ranked {
            let key = out[index];
            if !resident.contains(&key) {
                out[kept] = key;
                kept += 1;
            }
        }
        out[kept..].fill(u32::MAX);
        Ok(kept as u32)
    }
    pub fn ple_key(&self) -> [u8; 16] {
        self.header.ple
    }
    pub fn format(&self, layer: u32) -> Result<Format> {
        self.layers.get(layer as usize).map(|layer| layer.0).ok_or(Error::Invalid)
    }
    pub fn pcie(&self, layer: u32) -> Result<u32> {
        unsafe { record(
            self.data,
            u64::from(self.header.pcie) + u64::from(layer) * 4,
        ) }.map_err(Into::into)
    }
    pub fn initial(&self, layer: u32, expert: u32) -> Result<Initial> {
        unsafe { record(
            self.data,
            u64::from(self.header.initial)
                + (u64::from(layer) * u64::from(self.experts()) + u64::from(expert))
                    * size_of::<Initial>() as u64,
        ) }.map_err(Into::into)
    }
    pub(super) fn bind_sources(&mut self, sources: &modelos_core::image::Sources<'_>) -> Result<()> {
        for (layer, (f, parts)) in self.layers.iter_mut().enumerate() {
            let keys: [[u8; 16]; 3] = unsafe { record(
                self.data, u64::from(self.header.keys) + layer as u64 * 48,
            ) }?;
            for (i, key) in keys.iter().enumerate() {
                let object = sources.find(key).map_err(|_| Error::Invalid)?.ok_or(Error::Invalid)?;
                let (bytes, destination) = if i < 2 { (f.up, i as u64 * f.up) }
                    else { (f.bytes - f.down, f.down) };
                parts[i] = CachePart { logical: object.logical, bytes, destination };
            }
        }
        Ok(())
    }
}

impl super::Model<'_> {
    /// Pack the Image's named slots by their own immutable format bytes.
    /// Each slot leaves sector padding outside its payload. Chunk size
    /// follows large-page geometry; slot IDs, source keys
    /// and each blob's internal three-part ABI stay unchanged.
    pub fn pack_cache(
        &self,
        entries: &[u32],
        offsets: &mut [u64],
        chunks: &mut [modelos_core::model::CacheChunk],
    ) -> Result<usize> {
        if entries.is_empty() {
            return Ok(0);
        }
        if offsets.len() < entries.len() || chunks.is_empty() {
            return Err(Error::Capacity);
        }
        let blob = self.live().plan.cache_blob;
        if blob == 0 {
            return Err(Error::Invalid);
        }
        // Bound packed payloads by the largest blob's large-page period.
        let per = (2u64 << 20) >> blob.trailing_zeros().min(21);
        let limit = blob.checked_mul((entries.len() as u64).min(per))
            .and_then(|bytes| bytes.checked_add(4096)).ok_or(Error::Capacity)?;
        let experts = self.experts().experts();
        if experts == 0 {
            return Err(Error::Invalid);
        }
        let (mut c, mut base, mut used) = (0usize, 0u64, 0u64);
        chunks[0] = modelos_core::model::CacheChunk::EMPTY;
        for (slot, &entry) in entries.iter().enumerate() {
            let format = self.experts().format(entry / experts)?;
            let bytes = format.bytes.checked_add(1024 + 4095).ok_or(Error::Capacity)? & !4095;
            if bytes == 0 || bytes > limit {
                return Err(Error::Invalid);
            }
            if used.checked_add(bytes).ok_or(Error::Capacity)? > limit {
                chunks[c].bytes =
                    used.checked_add((2 << 20) - 1).ok_or(Error::Capacity)? & !((2 << 20) - 1);
                base = base.checked_add(chunks[c].bytes).ok_or(Error::Capacity)?;
                c += 1;
                *chunks.get_mut(c).ok_or(Error::Capacity)? = modelos_core::model::CacheChunk::EMPTY;
                used = 0;
            }
            if chunks[c].slots == 0 {
                chunks[c].first = u32::try_from(slot).map_err(|_| Error::Capacity)?;
                chunks[c].offset = base;
            }
            offsets[slot] = base.checked_add(used + modelos_core::disk::weights::FRONT).ok_or(Error::Capacity)?;
            chunks[c].slots += 1;
            used += bytes;
        }
        chunks[c].bytes =
            used.checked_add((2 << 20) - 1).ok_or(Error::Capacity)? & !((2 << 20) - 1);
        if self.experts().disk_initialization() {
            // No captured aliases constrain this cache. The common residency
            // owner places each chunk and later binds its real mapped VA.
            return Ok(c + 1);
        }
        // The captured cache base does not grant one contiguous free VA
        // span: unrelated original banks can lie farther along it. Relocate
        // whole chunks past every original alias/window, retaining their
        // packed physical size and the same slot/source identities.
        let image = self.image();
        let cache_va = self.live().plan.cache_base;
        let mut next = cache_va;
        for chunk in &mut chunks[..=c] {
            loop {
                let end = next.checked_add(chunk.bytes).ok_or(Error::Capacity)?;
                let mut after = next;
                let mut avoid = |va: u64, bytes: u64| -> Result<()> {
                    let last = va.checked_add(bytes).ok_or(Error::Capacity)?;
                    if next < last && va < end {
                        after = after.max(last);
                    }
                    Ok(())
                };
                for a in 0..image.program_aliases() {
                    let alias = image.alias(a).map_err(|_| Error::Invalid)?;
                    avoid(
                        alias.va,
                        image.bank(alias.bank).map_err(|_| Error::Invalid)?.bytes,
                    )?;
                }
                for tensors in [&image.tensors, image.controls()] {
                    for b in 0..tensors.banks() {
                        let bank = tensors.bank(b).map_err(|_| Error::Invalid)?;
                        for a in 0..bank.aliases {
                            let alias =
                                tensors.alias(bank.alias + a).map_err(|_| Error::Invalid)?;
                            avoid(alias.va, bank.bytes)?;
                        }
                    }
                }
                let context = image.graphs.context().map_err(|_| Error::Invalid)?;
                let local_end = context
                    .local_window
                    .checked_add(1 << 32)
                    .ok_or(Error::Capacity)?
                    .min(if context.shared_window > context.local_window {
                        context.shared_window
                    } else {
                        u64::MAX
                    });
                avoid(context.local_window, local_end - context.local_window)?;
                avoid(context.shared_window, 1 << 32)?;
                if after == next {
                    break;
                }
                next = after.checked_add((2 << 20) - 1).ok_or(Error::Capacity)? & !((2 << 20) - 1);
            }
            let offset = next.checked_sub(cache_va).ok_or(Error::Invalid)?;
            let delta = offset.checked_sub(chunk.offset).ok_or(Error::Invalid)?;
            for slot in chunk.first..chunk.first + chunk.slots {
                offsets[slot as usize] = offsets[slot as usize]
                    .checked_add(delta)
                    .ok_or(Error::Capacity)?;
            }
            chunk.offset = offset;
            next = next.checked_add(chunk.bytes).ok_or(Error::Capacity)?;
        }
        Ok(c + 1)
    }
    /// Source binding retains each layer's three ranges through transfer fences.
    /// Expert reads only offset those declarations; they do not resolve keys.
    pub fn expert_parts(&self, layer: u32, expert: u32) -> Result<[CachePart; 3]> {
        let mut parts = self.experts.layers.get(layer as usize).ok_or(Error::Invalid)?.1;
        for part in &mut parts { part.logical += u64::from(expert) * part.bytes; }
        Ok(parts)
    }
}

#[cfg(test)]
#[path = "experts_catalogue/tests.rs"]
mod tests;
