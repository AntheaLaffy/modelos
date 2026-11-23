// SPDX-License-Identifier: MIT
//! Shared speculative-prefix mechanics over already fenced token rows.
use modelos_core::gpu::{Error, Result};

/// Greedy rejection sampling: compare draft j with target sample j and retain
/// the matching prefix plus the first target correction (or the bonus token).
/// The retained input count is also vLLM's next num_accepted_tokens, including
/// the mandatory input at column zero. Stochastic sampling is not selected by
/// this Image's original ArgMax head.
pub fn accepted_prefix(drafts: &[u32], samples: &[u32]) -> Result<u32> {
    if samples.len() != drafts.len().checked_add(1).ok_or(Error::Bounds)? {
        return Err(Error::Invalid);
    }
    u32::try_from(
        drafts
            .iter()
            .zip(samples)
            .take_while(|(draft, sample)| draft == sample)
            .count()
            + 1,
    )
    .map_err(|_| Error::Bounds)
}
