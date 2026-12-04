// SPDX-License-Identifier: MIT
//! Typed locations written by the existing dense recorder as it emits commands.
use super::{
    layout::CONTEXT_ROOT_WORDS, CoherentFlag, CopyOperands, CopySlot,
};
use crate::gpu::{dma, entry::DriverWindows, launch::{self, LocalStorage}, Error, Result};
use core::{mem::MaybeUninit, num::NonZeroUsize};

/// Offsets written by the native encoder and consumed by slot relocation.
#[derive(Clone, Copy)]
pub(super) struct KernelSite {
    pub(super) bank: usize,
    pub(super) start: usize,
    pub(super) bytes: usize,
    pub(super) qmd: usize,
    pub(super) next: Option<NonZeroUsize>,
}

#[derive(Clone, Copy)]
pub(super) enum RelocationSite {
    Kernel(KernelSite),
    Captured { qmd: usize, next: Option<NonZeroUsize> },
    Argument { parameter: usize, port: u16, offset: u64, scale: u64 },
    Root { words: usize, descriptor: usize, initialize: bool },
    Copy {
        slot: CopySlot,
        worker: Option<usize>,
        patch: Option<usize>,
        arguments: Option<[u16; 2]>,
    },
    DescriptorUpload(CopySlot),
    Acquire { words: usize, value: u32 },
    Release { words: usize, value: u32 },
    Report { words: usize, end: bool },
    WorkerPublish { qmd: usize, port: usize },
    WorkerAcquire { words: usize, port: usize },
}

impl RelocationSite {
    pub(super) fn push_command(
        self,
        addresses: SlotAddresses,
        (windows, local): (&DriverWindows, &LocalStorage),
        workers: &[&CoherentFlag<'_>],
        emit: impl FnOnce(usize, &[u32]),
    ) -> Result<()> {
        match self {
            Self::Root { words, descriptor, initialize } => {
                let qmd = addresses.descriptor(descriptor);
                if initialize {
                    let local = launch::local_pushbuffer(local)?;
                    let root = launch::pushbuffer_with_windows(qmd, windows.local, windows.shared)?;
                    let mut command = [0; CONTEXT_ROOT_WORDS];
                    command[..local.len()].copy_from_slice(&local);
                    command[local.len()..].copy_from_slice(&root);
                    emit(words, &command);
                } else {
                    emit(words, &launch::pushbuffer(qmd));
                }
            }
            Self::Acquire { words, value } => {
                emit(words, &launch::acquire_words(addresses.signal, value, false))
            }
            Self::WorkerAcquire { words, port } => {
                let flag = workers.get(port).ok_or(Error::Invalid)?;
                emit(words, &launch::acquire_words(flag.range().address(), flag.value(), true))
            }
            Self::Release { words, value } => {
                emit(words, &dma::semaphore(addresses.signal, value, false))
            }
            Self::Report { words, end } => {
                emit(words, &dma::semaphore(addresses.report(end), 0, true))
            }
            _ => return Err(Error::Invalid),
        }
        Ok(())
    }
}

/// Caller-charged recording storage. Only Sequence fills entries.
#[derive(Clone, Copy)]
pub struct RelocationSlot(pub(super) Option<RelocationSite>);

impl RelocationSlot {
    pub(super) const EMPTY: Self = Self(None);

    /// Initialize a newly leased table in caller-owned storage before
    /// borrowing the entries for recording or retaining a manifest.
    pub fn initialize(storage: &mut [MaybeUninit<Self>]) -> &mut [Self] {
        storage.fill(MaybeUninit::new(Self::EMPTY));
        // Every element has just been initialized.
        unsafe { storage.assume_init_mut() }
    }
}

pub(super) fn sites(slots: &[RelocationSlot]) -> impl ExactSizeIterator<Item = RelocationSite> + DoubleEndedIterator + '_ {
    // A sealed trace contains only the prefix written by Sequence::note.
    slots.iter().map(|slot| slot.0.unwrap())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotAddresses {
    pub descriptors: u64,
    pub descriptor_source: Option<u64>,
    pub signal: u64,
    pub reports: Option<u64>,
}

impl SlotAddresses {
    pub(super) fn descriptor(self, offset: usize) -> u64 {
        self.descriptors + offset as u64
    }

    pub(super) fn descriptor_upload(self, bytes: usize) -> CopyOperands {
        CopyOperands {
            source: self.descriptor_source.unwrap(),
            destination: self.descriptors,
            bytes: bytes as u32,
        }
    }

    fn report(self, end: bool) -> u64 {
        self.reports.unwrap() + if end { 16 } else { 0 }
    }

}

pub(super) fn patch_qmd(
    descriptors: &mut [u8],
    qmd: usize,
    addresses: SlotAddresses,
    bank: Option<u64>,
    next: Option<NonZeroUsize>,
) {
    let successor = next.map(|offset| addresses.descriptor(offset.get()));
    let signal = addresses.signal;
    let bytes = &mut descriptors[qmd..qmd + 384];
    let (words, _) = bytes.as_chunks_mut::<4>();
    // QMDv5 release0, CB0 and dependent QMD0 address fields.
    words[15] = (signal as u32).to_le_bytes();
    let release = u32::from_le_bytes(words[16]);
    words[16] = ((release & !0x1ffffff) | (signal >> 32) as u32).to_le_bytes();
    if let Some(bank) = bank {
        words[42] = ((bank >> 6) as u32).to_le_bytes();
        let constant = u32::from_le_bytes(words[43]);
        words[43] = ((constant & !0x7ffff) | (bank >> 38) as u32).to_le_bytes();
    }
    if let Some(child) = successor {
        words[12] = ((child >> 8) as u32).to_le_bytes();
    }
}

pub(super) fn kernel(site: KernelSite, to: SlotAddresses, descriptors: &mut [u8]) {
    let bank = to.descriptor(site.bank);
    let params_begin = to.descriptor(site.start);
    let params_end = to.descriptor(site.start + site.bytes);
    patch_qmd(descriptors, site.qmd, to, Some(bank), site.next);
    for (offset, address) in [(0x110, bank), (0x348, params_begin), (0x350, params_end)] {
        descriptors[site.bank + offset..site.bank + offset + 8].copy_from_slice(&address.to_le_bytes());
    }
}

#[cfg(test)]
mod tests;
