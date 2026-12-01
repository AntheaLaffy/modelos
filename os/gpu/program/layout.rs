// SPDX-License-Identifier: MIT
use super::{CopySlot, Timing};
use crate::gpu::{
    cubin::align,
    entry::DriverWindows,
    launch::{self, LocalStorage},
    Result,
};

/// The CB0 placement of a launch in a complete composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DescriptorLayout {
    Native { constant0_bytes: usize },
    Captured { constant0_bytes: usize },
}

impl DescriptorLayout {
    /// Offsets within the descriptor staging already admitted by Sequence.
    pub(super) fn offsets(self, used: usize) -> (usize, usize, usize) {
        let at = (used + 255) & !255;
        match self {
            Self::Native { constant0_bytes } => {
                let qmd = (at + constant0_bytes + 255) & !255;
                (at, qmd, qmd + 384)
            }
            Self::Captured { constant0_bytes } => (at + 384, at, at + 384 + constant0_bytes),
        }
    }

}

pub(super) const CONTEXT_ROOT_WORDS: usize = 23;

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
    /// Each run needs a root and acquire. Allow 14 words per launch,
    /// enough for at most 7 runs per 8 launches. Add the first context setup,
    /// descriptor/input copies and timer commands.
    pub fn for_launches(bank: usize, kernels: usize, round: usize, copies: usize) -> Result<Self> {
        let descriptors = kernels * (align(bank, 256)? + 512);
        let push_words = (copies + 2) * CopySlot::WORDS + round * 14
            + CONTEXT_ROOT_WORDS - launch::ROOT_WORDS + Timing::PUSH_WORDS;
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
        Ok(self.kernels + self.push_words / 6)
    }
}
