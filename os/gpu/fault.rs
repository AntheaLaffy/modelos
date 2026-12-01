// SPDX-License-Identifier: MIT
//! C369 DMA notifications. The device's VALID store releases an entry; PUT is
//! only a cursor/error report, never proof that all entry words are visible.
//! This consumes metadata, not a placement, work, mapping or replay fence.
use crate::resources::{Error, Result};
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fault {
    pub address: u64,
    pub instance: u64,
    pub timestamp: u64,
    pub info: u32,
    pub engine: u32,
    pub instance_aperture: u32,
    pub address_aperture: u32,
}
impl Fault {
    /// Classification only. A service must additionally prove the actual
    /// instance/aperture, Object generation, declared role and owned VA range,
    /// then fence placement/mapping before it can post a hardware replay.
    pub fn missing_translation(&self) -> bool {
        self.info & (1 << 7) != 0
            && self.info & (1 << 30) != 0
            && self.info & (1 << 29) == 0
            && matches!(self.info & 31, 0 | 2)
    }
}
/// C369 packet after the common DMA-ring VALID/acquire check. Decoding is
/// separate from GET acknowledgement and never implies placement or replay.
pub fn decode(w: [u32; 8]) -> Fault {
    Fault {
        address: (w[3] as u64) << 32 | (w[2] & !4095) as u64,
        instance: (w[1] as u64) << 32 | (w[0] & !4095) as u64,
        timestamp: (w[5] as u64) << 32 | w[4] as u64,
        info: w[7],
        engine: w[6],
        instance_aperture: (w[0] >> 8) & 3,
        address_aperture: w[2] & 3,
    }
}
/// Optional producer binding (record43/boot32). NativeContextv2 stays intact.
/// roots==0 explicitly records identity only, with no replay permission.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Binding {
    pub version: u64,
    pub channel: u64,
    pub instance: u64,
    pub bytes: u64,
    pub aperture: u32,
    pub roots: u32,
    pub owned: u32,
    pub reserved: u32,
}
impl Binding {
    pub fn validate(&self) -> Result<()> {
        if self.version != 1
            || self.channel == 0
            || self.channel > u32::MAX as u64
            || self.instance == 0
            || self.instance & 4095 != 0
            || self.bytes < 0x208
            || self
                .instance
                .checked_add(self.bytes)
                .is_none_or(|n| n > 1u64 << 52)
            || !matches!(self.aperture, 0 | 2 | 3)
            || self.roots > 65
            || self.owned != 1
            || self.reserved != 0
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    pub fn accepts(&self, fault: &Fault) -> Result<()> {
        self.validate()?;
        if self.roots == 0 || !fault.missing_translation() {
            return Err(Error::Invalid);
        }
        if fault.instance != self.instance || fault.instance_aperture != self.aperture {
            return Err(Error::Missing);
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decode_preserves_exact_source_apertures() {
        let fault = decode([
            0xdeadb200, 0x12, 0xcdef0003, 0x23, 0x456, 0x789, 0x100, 0xc0000082,
        ]);
        assert_eq!(
            fault,
            Fault {
                address: 0x23cdef0000,
                instance: 0x12deadb000,
                timestamp: 0x78900000456,
                info: 0xc0000082,
                engine: 0x100,
                instance_aperture: 2,
                address_aperture: 3
            }
        );
    }
    #[test]
    fn actual_channel_aperture_is_required_and_identity_only_is_not_replay() {
        let mut binding = Binding {
            version: 1,
            channel: 9,
            instance: 0x400000,
            bytes: 4096,
            aperture: 0,
            roots: 1,
            owned: 1,
            reserved: 0,
        };
        let fault = Fault {
            instance: 0x400000,
            instance_aperture: 0,
            info: 0xc0000082,
            ..Fault::default()
        };
        assert_eq!(binding.accepts(&fault), Ok(()));
        binding.aperture = 2;
        assert_eq!(binding.accepts(&fault), Err(Error::Missing));
        binding.aperture = 0;
        binding.instance += 4096;
        assert_eq!(binding.accepts(&fault), Err(Error::Missing));
        binding.instance = fault.instance;
        binding.roots = 0;
        assert_eq!(binding.accepts(&fault), Err(Error::Invalid));
        binding.owned = 0;
        assert_eq!(binding.validate(), Err(Error::Invalid));
        assert_eq!(core::mem::size_of::<Binding>(), 48);
    }
    #[test]
    fn permissions_nonreplayable_and_protected_faults_are_not_first_touch() {
        let fault = |info| Fault {
            info,
            ..Fault::default()
        };
        assert!(fault(0xc0000080).missing_translation());
        assert!(fault(0xc0000082).missing_translation());
        for info in [0x80000082, 0xc0000002, 0xe0000082, 0xc0000081, 0xc0000086] {
            assert!(!fault(info).missing_translation());
        }
    }
}
