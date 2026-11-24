// SPDX-License-Identifier: MIT
//! Immutable Expert catalogue borrowed from the activated Image.
use super::record;
use core::mem::size_of;
use modelos_core::{Error, Result};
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
    reserved: u32,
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
    pub epoch: u64,
    pub readers: u32,
    pub moving: u32,
    pub preferred: u32,
    pub observed: u32,
}
pub struct Experts<'a> {
    data: &'a [u8],
    header: Header,
}
fn parse(data: &[u8]) -> Result<Experts<'_>> {
    let h: Header = record(data, 0)?;
    let layers = u64::from(h.layers);
    let count = layers
        .checked_mul(u64::from(h.experts))
        .ok_or(Error::Invalid)?;
    let pcie = u64::from(h.formats)
        .checked_add(
            layers
                .checked_mul(size_of::<Format>() as u64)
                .ok_or(Error::Invalid)?,
        )
        .ok_or(Error::Invalid)?;
    let initial = pcie
        .checked_add(layers * 4)
        .and_then(|n| n.checked_add(7))
        .ok_or(Error::Invalid)?
        & !7;
    let keys = initial
        .checked_add(
            count
                .checked_mul(size_of::<Initial>() as u64)
                .ok_or(Error::Invalid)?,
        )
        .ok_or(Error::Invalid)?;
    if h.magic != *b"MOSEXPR1"
        || !matches!(h.version, 1 | 2)
        || h.header as usize != size_of::<Header>()
        || h.bytes != data.len() as u64
        || count == 0
        || count > u32::MAX as u64
        || h.formats != h.header
        || u64::from(h.pcie) != pcie
        || u64::from(h.initial) != initial
        || u64::from(h.keys) != keys
        || keys.checked_add(layers * 48) != Some(h.bytes)
        || h.ple == [0; 16]
    {
        return Err(Error::Invalid);
    }
    for l in 0..layers {
        let f: Format = record(data, u64::from(h.formats) + l * size_of::<Format>() as u64)?;
        if f.n == 0
            || f.ff == 0
            || f.gu_row == 0
            || f.down_row == 0
            || f.bytes == 0
            || f.act == 0
            || f.hidden == 0
            || f.reserved != 0
            || f.gu_row.checked_mul(u64::from(f.ff)) != Some(f.up)
            || f.up.checked_mul(2) != Some(f.down)
            || f.down_row
                .checked_mul(u64::from(f.n))
                .and_then(|n| n.checked_add(f.down))
                != Some(f.bytes)
        {
            return Err(Error::Invalid);
        }
        for e in 0..u64::from(h.experts) {
            let i: Initial = record(
                data,
                initial + (l * u64::from(h.experts) + e) * size_of::<Initial>() as u64,
            )?;
            if (h.version == 1 && i.flags == 0)
                || (h.version == 2
                    && (i.flags != 0
                        || i.ram_allocation != 0
                        || i.gpu_allocation != 0
                        || i.ram_offset != 0
                        || i.gpu_offset != 0
                        || i.gpu_va != 0
                        || i.ram_gpu_va != 0))
                || i.flags & !3 != 0
                || (i.flags & 2 != 0) != (i.slot >= 0)
                || (i.flags & 2 != 0 && i.gpu_va == 0)
                || (i.flags & 1 != 0 && i.ram_gpu_va == 0)
                || i.bytes != f.bytes
                || i.cpu != 0
                || i.epoch != 0
                || i.readers != 0
                || i.moving != 0
            {
                return Err(Error::Invalid);
            }
        }
        for k in 0..3 {
            if record::<[u8; 16]>(data, keys + l * 48 + k * 16)? == [0; 16] {
                return Err(Error::Invalid);
            }
        }
    }
    Ok(Experts { data, header: h })
}
impl<'a> Experts<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        parse(data)
    }
    /// Cold native Images declare no cache placement or completed fill.
    pub fn disk_initialization(&self) -> bool {
        self.header.version == 2
    }
    pub fn layers(&self) -> u32 {
        self.header.layers
    }
    pub fn experts(&self) -> u32 {
        self.header.experts
    }
    /// The original profile's one-based ranks define the initial GPU slots.
    /// No rank is a completed fill. Unprofiled Experts remain ordinary misses.
    pub fn profile_slots(&self, out: &mut [u32]) -> Result<u32> {
        out.fill(u32::MAX);
        for layer in 0..self.layers() {
            for expert in 0..self.experts() {
                let rank = self.initial(layer, expert)?.preferred;
                if let Some(index) = rank.checked_sub(1).and_then(|r| usize::try_from(r).ok()) {
                    if let Some(slot) = out.get_mut(index) {
                        *slot = layer * self.experts() + expert;
                    }
                }
            }
        }
        Ok(out.iter().take_while(|&&entry| entry != u32::MAX).count() as u32)
    }
    /// Strata's ranked RAM complement excludes the cache's actually filled
    /// keys, independently of the candidate placement in `Initial`.
    /// The caller provides the whole grid so a GPU candidate limit cannot
    /// truncate the colder ranked entries. This selects keys only: their
    /// byte budget, reads and landed/kept state remain with the tier owner.
    pub fn profile_complement(&self, resident: &[u32], out: &mut [u32]) -> Result<u32> {
        let keys = usize::try_from(u64::from(self.layers()) * u64::from(self.experts()))
            .map_err(|_| Error::Capacity)?;
        let ranked = self.profile_slots(out.get_mut(..keys).ok_or(Error::Capacity)?)? as usize;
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
        if layer >= self.layers() {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            u64::from(self.header.formats) + u64::from(layer) * size_of::<Format>() as u64,
        )
    }
    pub fn pcie(&self, layer: u32) -> Result<u32> {
        if layer >= self.layers() {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            u64::from(self.header.pcie) + u64::from(layer) * 4,
        )
    }
    pub fn initial(&self, layer: u32, expert: u32) -> Result<Initial> {
        if layer >= self.layers() || expert >= self.experts() {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            u64::from(self.header.initial)
                + (u64::from(layer) * u64::from(self.experts()) + u64::from(expert))
                    * size_of::<Initial>() as u64,
        )
    }
    pub fn keys(&self, layer: u32) -> Result<[[u8; 16]; 3]> {
        if layer >= self.layers() {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            u64::from(self.header.keys) + u64::from(layer) * 48,
        )
    }
}

/// One faithful gate/up/down source slice for the owner's existing Move Ops.
/// logical is in this Model's catalogue namespace, not a physical disk offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertPart {
    pub logical: u64,
    pub bytes: u64,
    pub destination: u64,
}
impl super::Model<'_> {
    /// Candidate native slots follow the original profile. Captured slots
    /// follow the Image's residency table: `out[slot]` is
    /// `layer * experts + expert`. Returns the candidate prefix length.
    /// Only the captured path reads the residency Tensor initializer.
    pub fn cache_slots(&self, out: &mut [u32]) -> Result<u32> {
        if self.experts().disk_initialization() {
            return self.experts().profile_slots(out);
        }
        let residency = self.live().residency;
        let entries = u64::from(residency.layers) * u64::from(residency.experts);
        let tensors = &self.image().tensors;
        let (bank, offset) = (0..tensors.banks())
            .find_map(|b| {
                let bank = tensors.bank(b).ok()?;
                let alias = tensors.alias(bank.alias).ok()?;
                (residency.va >= alias.va && residency.va - alias.va + entries * 4 <= bank.bytes)
                    .then(|| (bank, residency.va - alias.va))
            })
            .ok_or(Error::Invalid)?;
        let span = (bank.first..bank.first + bank.count)
            .filter_map(|s| tensors.initialization(s).ok())
            .find(|s| offset >= s.offset && offset + entries * 4 <= s.offset + s.bytes)
            .ok_or(Error::Invalid)?;
        let modelos_core::image::Initialization::Payload(at) = span.source else {
            return Err(Error::Invalid);
        };
        let start = usize::try_from(at + (offset - span.offset)).map_err(|_| Error::Invalid)?;
        let table = self
            .image()
            .input()
            .get(start..start + entries as usize * 4)
            .ok_or(Error::Invalid)?;
        let mut named = 0u32;
        for (entry, word) in table.chunks_exact(4).enumerate() {
            let slot = i32::from_le_bytes(word.try_into().unwrap());
            if slot < 0 {
                continue;
            }
            named = named.max(slot as u32 + 1);
            if let Some(cell) = out.get_mut(slot as usize) {
                *cell = entry as u32;
            }
        }
        Ok(named)
    }
    /// Pack the Image's named slots by their own immutable format bytes.
    /// Chunk size follows the old large-page geometry; slot IDs, source keys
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
        let cache = modelos_core::model::Cache {
            va: self.live().plan.cache_base,
            blob: self.live().plan.cache_blob,
            slots: entries.len() as u32,
        };
        let limit = cache.chunk(0)?.ok_or(Error::Invalid)?.bytes;
        let experts = self.experts().experts();
        if experts == 0 {
            return Err(Error::Invalid);
        }
        let (mut c, mut base, mut used) = (0usize, 0u64, 0u64);
        chunks[0] = modelos_core::model::CacheChunk::EMPTY;
        for (slot, &entry) in entries.iter().enumerate() {
            let format = self.experts().format(entry / experts)?;
            let bytes = format.bytes.checked_add(4095).ok_or(Error::Capacity)? & !4095;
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
            offsets[slot] = base.checked_add(used).ok_or(Error::Capacity)?;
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
        let mut next = cache.va;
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
            let offset = next.checked_sub(cache.va).ok_or(Error::Invalid)?;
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
    /// Frozen Image keys resolve through the ONE source catalogue. Retain this
    /// Model and the selected read-only source binding through transfer fences.
    /// The recipe does not fetch, map, allocate or make an ExpertBlob ready.
    pub fn expert_parts(&self, layer: u32, expert: u32) -> Result<[ExpertPart; 3]> {
        let f = self.experts().format(layer)?;
        if f.tail != 0 || f.hadamard != 0 {
            return Err(Error::Invalid);
        }
        if expert >= self.experts().experts()
            || f.up.checked_mul(2) != Some(f.down)
            || f.down >= f.bytes
        {
            return Err(Error::Invalid);
        }
        let mut out = [ExpertPart {
            logical: 0,
            bytes: 0,
            destination: 0,
        }; 3];
        for (i, key) in self.experts().keys(layer)?.iter().enumerate() {
            let object = self
                .sources()
                .find(key)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Invalid)?;
            let (columns, rows, dtype, count, destination) = if i < 2 {
                (f.n, f.ff, f.gu_type, f.up, i as u64 * f.up)
            } else {
                (f.ff, f.n, f.down_type, f.bytes - f.down, f.down)
            };
            if object.kind != 1
                || object.dtype != dtype
                || object.shape
                    != [
                        u64::from(columns),
                        u64::from(rows),
                        u64::from(self.experts().experts()),
                        0,
                    ]
                || count.checked_mul(u64::from(self.experts().experts())) != Some(object.bytes)
            {
                return Err(Error::Invalid);
            }
            out[i] = ExpertPart {
                logical: object
                    .logical
                    .checked_add(u64::from(expert).checked_mul(count).ok_or(Error::Invalid)?)
                    .ok_or(Error::Invalid)?,
                bytes: count,
                destination,
            };
        }
        Ok(out)
    }
    /// The original typed PLE source object; hash/lookups remain worker work.
    pub fn ple_object(&self) -> Result<modelos_core::image::SourceObject> {
        self.sources()
            .find(&self.experts().ple_key())
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Invalid)
    }
}

#[cfg(test)]
#[path = "experts_catalogue/tests.rs"]
mod tests;
