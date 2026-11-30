// SPDX-License-Identifier: MIT
use super::{CopySlot, Timing};
use crate::gpu::{cubin::align, Error, Result};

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
    /// `round` launches and `copies` gather copies. Every model sizes its
    /// arenas by this one rule, because `Sequence` is the one encoder.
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
            .filter(|n| *n < (1 << 21))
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

    /// Exact inherited-context command geometry for a complete native composition.
    /// Give one CB0 size per kernel, including clustered launches. Count each
    /// emitted root, each separate native or worker acquire, every COPY
    /// including descriptor upload, and every standalone CE release or report.
    /// A worker publication occupies a QMD field and one relocation site.
    /// The returned site count also covers retaining the same recording.
    pub fn for_composition(
        banks: impl IntoIterator<Item = usize>,
        roots: usize,
        acquires: usize,
        copies: usize,
        semaphores: usize,
        worker_publications: usize,
    ) -> Result<(Self, usize)> {
        let mut descriptors = 0;
        let mut kernels = 0usize;
        for bank in banks {
            (_, _, descriptors) = descriptor_offsets(descriptors, bank)?;
            kernels = kernels.checked_add(1).ok_or(Error::Bounds)?;
        }
        if roots == 0 || roots > kernels || worker_publications > roots {
            return Err(Error::Invalid);
        }
        let mut push_words = 0usize;
        let mut sites = kernels.checked_add(worker_publications).ok_or(Error::Bounds)?;
        for (count, words) in [(roots, 10), (acquires, 6), (copies, CopySlot::WORDS), (semaphores, 8)] {
            push_words = count.checked_mul(words)
                .and_then(|extent| push_words.checked_add(extent))
                .ok_or(Error::Bounds)?;
            sites = sites.checked_add(count).ok_or(Error::Bounds)?;
        }
        if push_words >= 1 << 21 || descriptors > isize::MAX as usize {
            return Err(Error::Bounds);
        }
        Ok((Self { descriptors, push_words, kernels }, sites))
    }

    /// Bound the caller-owned relocation sites for recording and retaining
    /// this layout. Each native kernel adds one site in its descriptors.
    /// Every other site occupies a distinct span of at least six push words
    /// (the shortest is a semaphore acquire). Unsupported commands can still
    /// produce a fixed-binding Program even with sufficient storage.
    pub fn relocation_slots(self) -> Result<usize> {
        self.kernels
            .checked_add(self.push_words / 6)
            .ok_or(Error::Bounds)
    }
}

/// The aligned constant bank, QMD and end used by the one native encoder.
pub(super) fn descriptor_offsets(used: usize, bank_bytes: usize) -> Result<(usize, usize, usize)> {
    let bank = align(used, 256)?;
    let qmd = align(bank.checked_add(bank_bytes).ok_or(Error::Bounds)?, 256)?;
    let end = qmd.checked_add(384).ok_or(Error::Bounds)?;
    Ok((bank, qmd, end))
}
