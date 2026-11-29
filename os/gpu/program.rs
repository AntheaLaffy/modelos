// SPDX-License-Identifier: MIT
//! Owner-built Programs from original entry templates and live argument data.
//! Staging is unpublished until LIST upload and the final native channel fence.
mod kernel;
pub use kernel::KernelBinding;
mod timing;
pub use timing::{Duration, Timing};
mod storage;
pub use storage::overlap;
pub use storage::Storage;
mod flag;
pub use flag::CoherentFlag;
mod sequence;
pub use sequence::{CopyOperands, CopySlot, RecordedProgram, Recording, Sequence};
mod template;
pub use template::{ProgramTemplate, TemplateStorage};

mod arguments;
pub use arguments::{ArgumentSlot, KernelArguments, KernelLayout};
mod relocation;
pub use relocation::{RecordedRelocations, RelocationSite, RelocationSlot};

use super::{launch, Result};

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
        use super::Error;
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
            .and_then(|n| n.checked_mul(23))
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

    /// Bound the caller-owned relocation sites for recording and retaining
    /// this layout. Each native kernel adds one site in its descriptors.
    /// Every other site occupies a distinct span of at least six push words
    /// (the shortest is a semaphore acquire). Unsupported commands can still
    /// produce a fixed-binding Program even with sufficient storage.
    pub fn relocation_slots(self) -> Result<usize> {
        self.kernels
            .checked_add(self.push_words / 6)
            .ok_or(super::Error::Bounds)
    }
}

/// Publish a root for already uploaded immutable descriptors. The first root
/// keeps global instruction/constant/data refresh; later roots keep data.
pub fn root(address: u64, first: bool) -> Result<[u32; 10]> {
    let mut words = launch::pushbuffer(address)?;
    if !first {
        words[5] &= !((1 << 0) | (1 << 12));
    }
    Ok(words)
}
