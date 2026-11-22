// SPDX-License-Identifier: MIT
//! The selected bank is tied to retained Object leases and actual mappings.
//! Nominal bank0 addresses are inputs, never evidence of current ownership.
use super::{Error, Result};
use crate::{
    gpu::page_tables::Mapping,
    memory::{
        state::{Bank, Region},
        Lease, ObjectId,
    },
};
pub struct BankObject<'a> {
    pub range: u32,
    pub owner: &'a Lease,
    pub mapping: &'a Mapping,
}
pub struct BankBinding<'a> {
    bank: Bank<'a>,
    objects: &'a [BankObject<'a>],
}
/// Both the owner assignment and actual mapping remain borrowed. This range
/// does not initialize data or publish a Commit/Step completion.
pub struct BoundRange<'a> {
    owner: &'a Lease,
    mapping: &'a Mapping,
    offset: u64,
    bytes: u64,
}
impl<'a> BoundRange<'a> {
    pub fn object(&self) -> ObjectId {
        self.owner.object()
    }
    pub fn mapping(&self) -> &'a Mapping {
        self.mapping
    }
    pub fn offset(&self) -> u64 {
        self.offset
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn address(&self) -> u64 {
        self.mapping.virtual_address() + self.offset
    }
}
impl<'a> BankBinding<'a> {
    /// `owner` is the Engine's retained assignment for this selected bank, not
    /// an identity inferred from the rebound canonical alias. Initializing its
    /// bytes and excluding writers remain the same Engine Step's obligations.
    pub fn new(bank: Bank<'a>, objects: &'a [BankObject<'a>]) -> Result<Self> {
        if objects.len() != bank.ranges() as usize {
            return Err(Error::Invalid);
        }
        for (i, o) in objects.iter().enumerate() {
            let r = bank.range(o.range).map_err(bank_error)?;
            if o.owner.object() != o.mapping.object()
                || o.mapping.virtual_address() != r.selected
                || o.mapping.bytes() != r.bytes
            {
                return Err(Error::Stale);
            }
            for old in &objects[..i] {
                if old.range == o.range || old.owner.object() == o.owner.object() {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(Self { bank, objects })
    }
    pub fn selected(&self) -> u32 {
        self.bank.selected()
    }
    pub fn range(&self, address: u64, bytes: u64) -> Result<BoundRange<'a>> {
        let (i, offset) = self.bank.locate(address, bytes).map_err(bank_error)?;
        let o = self
            .objects
            .iter()
            .find(|o| o.range == i)
            .ok_or(Error::Missing)?;
        Ok(BoundRange {
            owner: o.owner,
            mapping: o.mapping,
            offset,
            bytes,
        })
    }
    /// Covers page-map readback, running state and all draft mirrors with the
    /// same retained bank identity. Late errors leave every Region unchanged.
    pub fn project(&self, regions: &mut [Region]) -> Result<()> {
        for r in regions.iter() {
            self.range(r.address, r.bytes)?;
            if r.mirror != 0 {
                self.range(r.mirror, r.bytes)?;
            }
        }
        for r in regions {
            r.address = self.range(r.address, r.bytes)?.address();
            if r.mirror != 0 {
                r.mirror = self.range(r.mirror, r.bytes)?.address();
            }
        }
        Ok(())
    }
}

fn bank_error(error: crate::memory::BankError) -> Error {
    match error {
        crate::memory::BankError::Invalid => Error::Invalid,
        crate::memory::BankError::Missing => Error::Missing,
    }
}
