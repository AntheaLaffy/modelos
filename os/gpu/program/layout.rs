// SPDX-License-Identifier: MIT
use super::{CopySlot, Timing};
use crate::gpu::{
    channel::PUSH_WORD_LIMIT,
    cubin::align,
    entry::DriverWindows,
    launch::{self, LocalStorage},
    Error, Result,
};

/// The CB0 placement of a launch in a complete composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DescriptorLayout {
    Native { constant0_bytes: usize },
    Captured { constant0_bytes: usize },
}

impl DescriptorLayout {
    pub(super) fn aligned_offsets(self, stage: &[u8], base: u64, used: usize) -> Result<(usize, usize, usize)> {
        if stage.as_ptr() as usize & 3 != 0 {
            return Err(Error::Invalid);
        }
        self.offsets(stage.len(), base, used)
    }

    pub(super) fn offsets(self, capacity: usize, base: u64, used: usize) -> Result<(usize, usize, usize)> {
        if base == 0 || base & 255 != 0 {
            return Err(Error::Invalid);
        }
        let at = align(used, 256)?;
        let (bank, qmd, end) = match self {
            Self::Native { constant0_bytes } => {
                let qmd = align(at.checked_add(constant0_bytes).ok_or(Error::Bounds)?, 256)?;
                (at, qmd, qmd.checked_add(384).ok_or(Error::Bounds)?)
            }
            Self::Captured { constant0_bytes } => {
                let bank = at.checked_add(384).ok_or(Error::Bounds)?;
                (bank, at, bank.checked_add(constant0_bytes).ok_or(Error::Bounds)?)
            }
        };
        if end > capacity || base.checked_add(qmd as u64).is_none_or(|address| address >= 1 << 40) {
            return Err(Error::Bounds);
        }
        Ok((bank, qmd, end))
    }
}

const CONTEXT_ROOT_WORDS: usize = 23;

pub(super) fn emit_root(
    descriptor: u64,
    context: Option<(&DriverWindows, &LocalStorage)>,
    emit: impl FnOnce(&[u32]) -> Result<()>,
) -> Result<()> {
    let Some((windows, local)) = context else {
        return emit(&launch::pushbuffer(descriptor)?);
    };
    let local = launch::local_pushbuffer(local)?;
    let root = launch::pushbuffer_with_windows(descriptor, windows.local, windows.shared)?;
    let mut words = [0; CONTEXT_ROOT_WORDS];
    words[..local.len()].copy_from_slice(&local);
    words[local.len()..].copy_from_slice(&root);
    emit(&words)
}

/// One retained descriptor arena and one hardware-bounded pushbuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingLayout {
    pub descriptors: usize,
    pub push_words: usize,
    pub kernels: usize,
}
impl StagingLayout {
    /// The recorder's own capacity for `kernels` resident descriptors whose
    /// largest constant bank is `bank` bytes, and for one Program of at most
    /// `round` launches and `copies` gather copies.
    ///
    /// `Sequence` aligns CB0 and the QMD to 256; the 384-byte QMD leaves 128
    /// bytes before the next CB0, and the first CB0 is already aligned. Each
    /// copy is 17 CAB5 words and 6 acquire words; each compute run is 10 root
    /// words and 6 acquire words, and the bound allows 14 words a launch,
    /// which holds while a Program has at most 7 runs for every 8 launches
    /// (a recording past it is refused with Bounds, never written); first
    /// context setup adds 13 words; descriptor and causal-input publication
    /// are two more copies; the device timer adds its own words.
    pub fn for_launches(bank: usize, kernels: usize, round: usize, copies: usize) -> Result<Self> {
        if round == 0 || round > kernels {
            return Err(Error::Invalid);
        }
        let stride = bank
            .checked_add(255)
            .map(|n| n & !255)
            .and_then(|n| n.checked_add(512))
            .ok_or(Error::Bounds)?;
        let descriptors = kernels.checked_mul(stride).ok_or(Error::Bounds)?;
        let push_words = copies
            .checked_add(2)
            .and_then(|n| n.checked_mul(CopySlot::WORDS))
            .and_then(|n| round.checked_mul(14).and_then(|k| n.checked_add(k)))
            .and_then(|n| n.checked_add(13 + Timing::PUSH_WORDS))
            .filter(|&words| words < PUSH_WORD_LIMIT as usize)
            .ok_or(Error::Bounds)?;
        if descriptors > isize::MAX as usize {
            return Err(Error::Bounds);
        }
        Ok(Self {
            descriptors,
            push_words,
            kernels,
        })
    }

    /// Bound relocation sites in an ordinary recording without QMD worker
    /// publications. Each kernel has one site in descriptors. Pushbuffer
    /// sites occupy at least six words each. Add a slot per worker
    /// publication and per explicit readback argument declaration.
    pub fn relocation_slots(self) -> Result<usize> {
        self.kernels
            .checked_add(self.push_words / 6)
            .ok_or(Error::Bounds)
    }
}
