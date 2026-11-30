// SPDX-License-Identifier: MIT
//! The selected bank is tied to retained Object leases and actual mappings.
//! Nominal bank0 addresses are inputs, never evidence of current ownership.
use super::{Error, Result};
use crate::{
    gpu::page_tables::Mapping,
    memory::{
        state::{transfer::MappedRange, Bank, Region},
        Lease,
    },
};
pub struct BankObject<'a> {
    pub range: u32,
    pub owner: &'a Lease,
    pub mapping: &'a Mapping,
}
pub struct BankBinding<'a> {
    bank: Bank<'a>,
    objects: Objects<'a>,
}
enum Objects<'a> {
    Assigned(&'a [BankObject<'a>]),
    Retained(&'a [&'a Mapping]),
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
            let (_, address, bytes) = bank.range(o.range).map_err(bank_error)?;
            if o.owner.object() != o.mapping.object()
                || o.mapping.virtual_address() != address
                || o.mapping.bytes() != bytes
            {
                return Err(Error::Stale);
            }
            for old in &objects[..i] {
                if old.range == o.range || old.owner.object() == o.owner.object() {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(Self {
            bank,
            objects: Objects::Assigned(objects),
        })
    }
    /// Bind the activation's existing state assignment, whose actual mapping
    /// already pins its Object generation. No extra leases or mappings.
    ///
    /// # Safety
    /// The activation owner assigned these exact retained mappings to this
    /// selected bank. Their MMU fences completed and the owner keeps them
    /// and their backing, excludes relocation/reassignment and orders all
    /// state readers/writers until the same Step drains. A matching VA alone
    /// does not establish that assignment or initialize the state.
    pub unsafe fn after_activation(bank: Bank<'a>, mappings: &'a [&'a Mapping]) -> Result<Self> {
        for i in 0..bank.ranges() {
            let (_, address, bytes) = bank.range(i).map_err(bank_error)?;
            retained(mappings, address, bytes)?;
        }
        Ok(Self {
            bank,
            objects: Objects::Retained(mappings),
        })
    }
    pub fn selected(&self) -> u32 {
        self.bank.selected()
    }
    pub fn range(&self, address: u64, bytes: u64) -> Result<MappedRange<'a>> {
        match &self.objects {
            Objects::Assigned(objects) => {
                let (index, offset) = self.bank.locate(address, bytes).map_err(bank_error)?;
                let entry = objects.iter().find(|entry| entry.range == index).ok_or(Error::Missing)?;
                MappedRange::new(entry.mapping, offset, bytes).map_err(|_| Error::Invalid)
            }
            Objects::Retained(mappings) => {
                let address = self.bank.address(address, bytes).map_err(bank_error)?;
                retained_range(mappings, address, bytes).map_err(|error| match error {
                    crate::gpu::Error::Missing => Error::Missing,
                    _ => Error::Invalid,
                })
            }
        }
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

/// `bytes` at `address` as one range over `mappings`: the Mapping that holds
/// the first byte and the Mappings that continue it in VA order (`retained`).
/// A copy operand across a KV's extents resolves through each extent.
pub fn retained_range<'a>(
    mappings: &'a [&'a Mapping],
    address: u64,
    bytes: u64,
) -> crate::gpu::Result<MappedRange<'a>> {
    let (mapping, more) = retained(mappings, address, bytes).map_err(|error| match error {
        Error::Missing => crate::gpu::Error::Missing,
        _ => crate::gpu::Error::Invalid,
    })?;
    MappedRange::over(mapping, more, address - mapping.virtual_address(), bytes)
}

/// The Mapping holding `address` and, when `bytes` run past its end, the
/// Mappings that continue it in VA order: a KV's extents after its first,
/// listed one after another as `Resources::mappings` lists them. Two
/// Mappings holding one address are refused rather than guessed.
fn retained<'a>(
    mappings: &'a [&'a Mapping],
    address: u64,
    bytes: u64,
) -> Result<(&'a Mapping, &'a [&'a Mapping])> {
    let holder = |at: u64| -> Result<usize> {
        let mut selected = None;
        for (i, m) in mappings.iter().enumerate() {
            if at >= m.virtual_address() && at - m.virtual_address() < m.bytes() {
                if selected.is_some() {
                    return Err(Error::Invalid);
                }
                selected = Some(i);
            }
        }
        selected.ok_or(Error::Missing)
    };
    let mapping = mappings[holder(address)?];
    let last = address.checked_add(bytes).ok_or(Error::Missing)?;
    let mut end = mapping.virtual_address() + mapping.bytes();
    if last <= end {
        return Ok((mapping, &[]));
    }
    let start = holder(end)?;
    let mut stop = start;
    while end < last {
        let next = mappings.get(stop).ok_or(Error::Missing)?;
        if next.virtual_address() != end {
            return Err(Error::Missing);
        }
        end += next.bytes();
        stop += 1;
    }
    Ok((mapping, &mappings[start..stop]))
}
