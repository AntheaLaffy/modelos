// SPDX-License-Identifier: MIT
//! Strata's default conversation-checkpoint decisions. Snapshot allocation,
//! pins, transfers and Version publication stay with the shared state owner.
//! Source: generate.cpp's checkpoint_at/request cuts, program/conv_cache.hpp.

use crate::flash::{state, Model};
use modelos_core::{
    gpu::{self, page_tables::Mapping},
    image::BankBinding,
    memory::{
        state::transfer::{CopyPlan, Direction, MappedRange},
        Region,
    },
};

#[path = "checkpoint_frame.rs"]
mod frame;
pub(crate) use frame::{ConversationFrame, ConversationLayout};
#[path = "checkpoint_cache.rs"]
pub(super) mod cache;
#[path = "checkpoint_save.rs"]
pub(super) mod save;

const CHECKPOINTS: usize = 6;

impl Model<'_> {
    pub(crate) fn conversation_layout(&self) -> modelos_core::Result<ConversationLayout> {
        ConversationLayout::new(self)
    }
    /// Plan the original running-state save/restore through Memory's existing
    /// checked transfer path. Regions and snapshot storage are caller charged.
    /// The owner retains the exact bank/Mapping pins and fences the producing
    /// state and transfer before exposing a checkpoint or publishing Version.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conversation_copy<'a>(
        &self,
        position: u64,
        bank: &'a BankBinding<'a>,
        regions: &'a mut [Region],
        live: &'a [&'a Mapping],
        snapshot: MappedRange<'a>,
        direction: Direction,
    ) -> gpu::Result<CopyPlan<'a>> {
        let raw = self.state().map_err(|_| gpu::Error::Invalid)?;
        let (count, _) =
            state::running_regions(raw, position, regions).map_err(|_| gpu::Error::Invalid)?;
        let regions = regions
            .get_mut(..count as usize)
            .ok_or(gpu::Error::Bounds)?;
        for region in regions.iter_mut() {
            region.address = self
                .bank_operand(bank, region.address, region.bytes)?
                .address();
            if region.mirror != 0 {
                region.mirror = self
                    .bank_operand(bank, region.mirror, region.bytes)?
                    .address();
            }
        }
        CopyPlan::new(regions, live, snapshot, direction)
    }
}

/// A completed running-state Snapshot owned elsewhere, with its immutable
/// dependency tokens. `K` names the shared owner's retained Snapshot entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CachedCheckpoint<'a, K> {
    pub tokens: &'a [u32],
    pub snapshot: K,
}
#[derive(Clone, Copy)]
struct Entry<'a, K> {
    checkpoint: CachedCheckpoint<'a, K>,
    used: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CheckpointResume<K> {
    Live { position: usize },
    Snapshot { position: usize, snapshot: K },
}

/// Retention metadata for one selected bank's positional history chain.
/// The caller retains Snapshot pins/tokens independently, prunes before each
/// positional rewrite, and publishes only after the exact save has fenced.
/// This table performs no allocation, transport or device-state validation.
pub(crate) struct CheckpointPolicy<'a, K> {
    entries: [Option<Entry<'a, K>>; CHECKPOINTS],
    clock: u64,
}
impl<'a, K: Copy + Eq> CheckpointPolicy<'a, K> {
    pub const CAPACITY: usize = CHECKPOINTS;
    pub const fn new() -> Self {
        Self {
            entries: [None; CHECKPOINTS],
            clock: 0,
        }
    }
    fn stamp(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }
    /// Source checkpoint_at: an existing length is a use, with no new copy.
    pub fn touch(&mut self, position: usize) -> Option<CachedCheckpoint<'a, K>> {
        let at = self
            .entries
            .iter()
            .position(|e| e.is_some_and(|e| e.checkpoint.tokens.len() == position))?;
        let used = self.stamp();
        let entry = self.entries[at].as_mut()?;
        entry.used = used;
        Some(entry.checkpoint)
    }
    /// Record an already completed save. Return the displaced (or unused
    /// duplicate) handle to its owner, which still drains/releases its pins.
    /// The tokens must extend this bank's retained positional history chain.
    pub fn record(
        &mut self,
        checkpoint: CachedCheckpoint<'a, K>,
    ) -> Option<CachedCheckpoint<'a, K>> {
        if checkpoint.tokens.is_empty() {
            return Some(checkpoint);
        }
        if let Some(existing) = self.touch(checkpoint.tokens.len()) {
            return (existing.snapshot != checkpoint.snapshot).then_some(checkpoint);
        }
        let at = self
            .entries
            .iter()
            .position(Option::is_none)
            .unwrap_or_else(|| {
                // conv_cache::eviction_victim: pin the chain root, rotate others
                // by least recent use. Physical slots need not be length ordered.
                let root = self
                    .entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.unwrap().checkpoint.tokens.len())
                    .unwrap()
                    .0;
                self.entries
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != root)
                    .min_by_key(|(_, e)| e.unwrap().used)
                    .unwrap()
                    .0
            });
        let retired = self.entries[at].take().map(|e| e.checkpoint);
        self.entries[at] = Some(Entry {
            checkpoint,
            used: self.stamp(),
        });
        retired
    }
    /// Mount the deepest retained prefix. As in Strata, an equally deep live
    /// session wins and does not need a restore. As in generate.cpp's
    /// starts_with, leave the prompt's last row for the first sampling window.
    /// Snapshot matches update LRU.
    pub fn resume(&mut self, prompt: &[u32], live: Option<&[u32]>) -> Option<CheckpointResume<K>> {
        let live = live.filter(|tokens| {
            !tokens.is_empty() && tokens.len() < prompt.len() && prompt.starts_with(tokens)
        });
        let best = self.best(prompt);
        if let Some(tokens) =
            live.filter(|tokens| best.is_none_or(|e| tokens.len() >= e.tokens.len()))
        {
            return Some(CheckpointResume::Live {
                position: tokens.len(),
            });
        }
        let checkpoint = best?;
        let _ = self.touch(checkpoint.tokens.len());
        Some(CheckpointResume::Snapshot {
            position: checkpoint.tokens.len(),
            snapshot: checkpoint.snapshot,
        })
    }
    /// Source batch admission keeps one longest matching checkpoint, strictly
    /// before the consumed live end. This selects a key, not a state copy.
    pub fn best(&self, sequence: &[u32]) -> Option<CachedCheckpoint<'a, K>> {
        self.entries
            .iter()
            .flatten()
            .filter(|e| {
                e.checkpoint.tokens.len() < sequence.len()
                    && sequence.starts_with(e.checkpoint.tokens)
            })
            .max_by_key(|e| e.checkpoint.tokens.len())
            .map(|e| e.checkpoint)
    }
    /// Before rewriting positions from `resume`, drop snapshots beyond it or
    /// off this prompt's path. Return handles; this is no release/copy fence.
    pub fn rewriting(
        &mut self,
        prompt: &[u32],
        resume: usize,
    ) -> [Option<CachedCheckpoint<'a, K>>; CHECKPOINTS] {
        core::array::from_fn(|i| {
            if self.entries[i].is_some_and(|e| {
                e.checkpoint.tokens.len() > resume || !prompt.starts_with(e.checkpoint.tokens)
            }) {
                self.entries[i].take().map(|e| e.checkpoint)
            } else {
                None
            }
        })
    }
    pub fn clear(&mut self) -> [Option<CachedCheckpoint<'a, K>>; CHECKPOINTS] {
        core::array::from_fn(|i| self.entries[i].take().map(|e| e.checkpoint))
    }
}

/// Default source cuts (turn/root) and periodic saves at completed chunks.
/// These are positions only, not assertions that state exists at a position.
pub(crate) struct CheckpointBoundaries {
    pub root: Option<usize>,
    pub turn: Option<usize>,
    next_periodic: usize,
}
impl CheckpointBoundaries {
    pub const TURN_TOKEN: u32 = 248045;
    pub const ROOT_MIN: usize = 2048;
    pub const INTERVAL: usize = 16384;

    pub fn new(prompt: &[u32], resume: usize, from_zero: bool, turn_token: u32) -> Self {
        let turn = prompt
            .iter()
            .enumerate()
            .rfind(|(i, token)| *i > resume && **token == turn_token)
            .map(|(i, _)| i);
        let root = if from_zero {
            turn.and_then(|last| {
                prompt
                    .iter()
                    .enumerate()
                    .take(last)
                    .skip(1)
                    .find(|(_, token)| **token == turn_token)
                    .filter(|(i, _)| *i >= Self::ROOT_MIN)
                    .map(|(i, _)| i)
            })
        } else {
            None
        };
        Self {
            root,
            turn,
            next_periodic: resume.saturating_add(Self::INTERVAL),
        }
    }
    /// Split only for source turn/root cuts; periodic saves do not alter the
    /// prefill's existing chunk geometry (generate.cpp:10736).
    pub fn limit(&self, after: usize, proposed_end: usize) -> usize {
        [self.root, self.turn]
            .into_iter()
            .flatten()
            .filter(|&at| after < at && at < proposed_end)
            .min()
            .unwrap_or(proposed_end)
    }
    pub fn after_chunk(&mut self, consumed: usize) -> bool {
        let due = self.due(consumed);
        let periodic = consumed >= self.next_periodic;
        if periodic {
            self.next_periodic = consumed.saturating_add(Self::INTERVAL);
        }
        due
    }
    pub fn due(&self, consumed: usize) -> bool {
        consumed >= self.next_periodic || self.root == Some(consumed) || self.turn == Some(consumed)
    }
}

#[cfg(test)]
#[path = "checkpoints_tests.rs"]
mod tests;
