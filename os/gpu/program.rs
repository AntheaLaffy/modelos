// SPDX-License-Identifier: MIT
//! Owner-built Programs from original entry templates and live argument data.
//! Staging is unpublished until LIST upload and the final native channel fence.
mod kernel;
pub use kernel::KernelBinding;
mod timing;
pub use timing::{Timing,Duration};
mod storage;
pub use storage::Storage;
pub use storage::overlap;
mod flag;
pub use flag::CoherentFlag;
mod sequence;
pub use sequence::{CopySlot, Sequence,Recording};

use super::{launch, Result};

/// One retained descriptor arena and one hardware-bounded pushbuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingLayout {
    pub descriptors: usize,
    pub push_words: usize,
    pub kernels: usize,
}

/// Publish a root for already uploaded immutable descriptors. The first root
/// keeps global instruction/constant/data refresh; later roots keep data.
pub fn root(address:u64, first:bool) -> Result<[u32;8]> {
    let mut words=launch::pushbuffer(address)?;
    if !first { words[3]&=!((1<<0)|(1<<12)); }
    Ok(words)
}
