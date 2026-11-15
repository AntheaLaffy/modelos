// SPDX-License-Identifier: MIT
//! Bounded logical payload verification AFTER the exact original disk Step.
//! CRC does not invent a DMA/CPU-alias proof, initialize model state or Commit.
use super::FencedLoad;
use crate::{
    image::{checksum::Crc32, BootSegment},
    memory::{Error, Kind, Lease, ObjectMemory, Result, Tier},
};
/// Original target pin plus its coherent CPU view, checked in bounded slices.
/// A partial check cannot expose initialized bootstrap bytes.
#[must_use = "Keep the original target and its exclusive CPU alias through verification"]
pub struct Verification<'a> {
    target: &'a Lease,
    segment: BootSegment,
    cpu: &'a [u8],
    at: usize,
    crc: Crc32,
    failed: bool,
}
impl<'a> FencedLoad<'a> {
    /// Validate the SAME target Object generation/extent and start its logical
    /// checksum. Transport padding remains retained but is not checksum input.
    /// # Safety
    /// cpu is the EXACT coherent CPU alias of the original target after this
    /// actual data fence, not another buffer with matching bytes. Original pin,
    /// mapping and exclusivity survive every consumer; no CPU/GPU/DMA writer
    /// changes any bytes through verification and the returned payload lifetime.
    pub unsafe fn checking<'b, const O: usize, const R: usize>(
        self,
        memory: &ObjectMemory<O, R>,
        cpu: &'b [u8],
    ) -> Result<Verification<'b>>
    where
        'a: 'b,
    {
        let object = memory.get(self.object())?;
        let segment = self.segment();
        if object.location.tier != Tier::Ram
            || object.kind != Kind::Program
            || object.location.address != segment.physical
            || object.bytes != self.transferred_bytes()
            || object.bytes != cpu.len() as u64
            || segment.bytes == 0
            || segment.bytes > object.bytes
            || segment.bytes > isize::MAX as u64
        {
            return Err(Error::Invalid);
        }
        Ok(Verification {
            target: self.load.target,
            segment,
            cpu,
            at: 0,
            crc: Crc32::new(),
            failed: false,
        })
    }
}
impl Verification<'_> {
    /// One owner pass checks at most 4KiB, with no hidden wait or I/O loop.
    /// Returns true only when every original logical byte matches its CRC.
    pub fn advance(&mut self) -> Result<bool> {
        if self.failed {
            return Err(Error::Invalid);
        }
        let end = self
            .at
            .saturating_add(4096)
            .min(self.segment.bytes as usize);
        self.crc.update(&self.cpu[self.at..end]);
        self.at = end;
        if self.at == self.segment.bytes as usize && self.crc.value() != self.segment.crc {
            self.failed = true;
            return Err(Error::Invalid);
        }
        Ok(self.at == self.segment.bytes as usize)
    }
}
impl<'a> Verification<'a> {
    /// Failure returns this same partial/failed owner, never an early byte view.
    pub fn finish(self) -> core::result::Result<VerifiedPayload<'a>, Self> {
        if self.failed || self.at != self.segment.bytes as usize {
            return Err(self);
        }
        Ok(VerifiedPayload {
            target: self.target,
            segment: self.segment,
            bytes: &self.cpu[..self.segment.bytes as usize],
        })
    }
}
/// Original logical bytes after actual disk fence, CPU alias and checksum.
/// This is not GPU bootstrap completion, initialized weights/KV or model Ready.
pub struct VerifiedPayload<'a> {
    target: &'a Lease,
    segment: BootSegment,
    bytes: &'a [u8],
}
impl VerifiedPayload<'_> {
    /// Original immutable logical byte view; no copied padded image is made.
    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }
    /// Original target identity/generation retained by the SAME source Scope.
    pub fn object(&self) -> crate::resources::ObjectId {
        self.target.object()
    }
    /// The exact source descriptor, including expected logical CRC.
    pub fn segment(&self) -> BootSegment {
        self.segment
    }
}
