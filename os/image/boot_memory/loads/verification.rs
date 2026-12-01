// SPDX-License-Identifier: MIT
//! Bounded logical payload verification AFTER the exact original disk Step.
//! CRC does not invent a DMA/CPU-alias proof, initialize model state or Commit.
use super::FencedLoad;
use crate::{
    image::{checksum::Crc32, BootSegment},
    memory::{Error, Lease, Result},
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
    /// Validate the SAME target Object/extent and start its logical
    /// checksum. Transport padding remains retained but is not checksum input.
    /// # Safety
    /// cpu is the EXACT coherent CPU alias of the original target after this
    /// actual data fence, not another buffer with matching bytes. Original pin,
    /// mapping and exclusivity survive every consumer; no CPU/GPU/DMA writer
    /// changes any bytes through verification and the returned payload lifetime.
    pub unsafe fn checking<'b>(self, cpu: &'b [u8]) -> Verification<'b>
    where
        'a: 'b,
    {
        let segment = self.segment();
        Verification {
            target: self.load.target,
            segment,
            cpu,
            at: 0,
            crc: Crc32::new(),
            failed: false,
        }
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
    /// Original target identity retained by the SAME source Scope.
    pub fn object(&self) -> crate::resources::ObjectId {
        self.target.object()
    }
    /// The exact source descriptor, including expected logical CRC.
    pub fn segment(&self) -> BootSegment {
        self.segment
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        image::checksum::crc,
        memory::{Kind, ObjectMemory, Tier},
        resources::Range,
    };

    fn segment(bytes: usize, crc: u32) -> BootSegment {
        BootSegment {
            kind: 0,
            device: 0,
            physical: 0,
            bytes: bytes as u64,
            sector: 0,
            crc,
            source_device: 0,
        }
    }

    fn lease(memory: &mut ObjectMemory<8, 16>) -> Lease {
        memory.add_range(Tier::Ram, Range { address: 0x1000, bytes: 0x4000 }).unwrap();
        let object = memory.import(Kind::Program, Tier::Ram, Range { address: 0x1000, bytes: 0x4000 }).unwrap();
        memory.pin(object).unwrap()
    }

    fn verification<'a>(lease: &'a Lease, cpu: &'a [u8], segment: BootSegment) -> Verification<'a> {
        Verification { target: lease, segment, cpu, at: 0, crc: Crc32::new(), failed: false }
    }

    #[test]
    fn a_payload_is_checked_in_4kib_passes_and_finishes_with_its_logical_bytes() {
        let mut memory = ObjectMemory::new(7);
        let lease = lease(&mut memory);
        // The CPU view is padded to a whole sector; only the logical bytes count.
        let mut cpu = std::vec![0xa5u8; 10_240];
        let logical = 9000;
        for (i, b) in cpu[..logical].iter_mut().enumerate() {
            *b = i as u8;
        }
        let expected = crc(&cpu[..logical]);
        let mut check = verification(&lease, &cpu, segment(logical, expected));
        assert_eq!(check.advance(), Ok(false));
        assert_eq!(check.at, 4096);
        assert_eq!(check.advance(), Ok(false));
        assert_eq!(check.at, 8192);
        assert_eq!(check.advance(), Ok(true));
        assert_eq!(check.at, logical);
        let Ok(payload) = check.finish() else {
            panic!("every logical byte matched its CRC");
        };
        assert_eq!(payload.bytes(), &cpu[..logical]);
        assert_eq!(payload.segment().crc, expected);
        assert_eq!(payload.object(), lease.object());
    }

    #[test]
    fn an_unfinished_check_returns_the_same_owner_and_no_bytes() {
        let mut memory = ObjectMemory::new(7);
        let lease = lease(&mut memory);
        let cpu = std::vec![7u8; 8192];
        let mut check = verification(&lease, &cpu, segment(8192, crc(&cpu)));
        assert_eq!(check.advance(), Ok(false));
        let Err(mut check) = check.finish() else {
            panic!("half the payload is not a verified view");
        };
        assert_eq!(check.advance(), Ok(true));
        assert!(check.finish().is_ok());
    }

    #[test]
    fn a_crc_mismatch_fails_once_and_stays_failed() {
        let mut memory = ObjectMemory::new(7);
        let lease = lease(&mut memory);
        let cpu = std::vec![3u8; 100];
        let mut check = verification(&lease, &cpu, segment(100, crc(&cpu) ^ 1));
        assert_eq!(check.advance(), Err(Error::Invalid));
        // A failed check never reports progress again and never yields bytes.
        assert_eq!(check.advance(), Err(Error::Invalid));
        assert!(check.finish().is_err());
    }

    #[test]
    fn an_empty_payload_is_complete_when_its_crc_is_the_empty_crc() {
        let mut memory = ObjectMemory::new(7);
        let lease = lease(&mut memory);
        let mut check = verification(&lease, &[], segment(0, 0));
        assert_eq!(check.advance(), Ok(true));
        let Ok(payload) = check.finish() else {
            panic!("empty bytes match the empty CRC");
        };
        assert!(payload.bytes().is_empty());
    }
}
