// SPDX-License-Identifier: MIT
//! Per-Request greedy MTP state, stored in the existing charged input slot.
//! These are known proposals/picks, never a Memory Version or a device fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Speculation {
    pub drafts_at: u32,
    pub draft_input: u32,
    pub drafts: [u32; 2],
    pub draft_count: u32,
    pub kept_at: u32,
    pub kept: [u32; 3],
    pub keep: u32,
    pub previous: u32,
    pub staged_at: u32,
    pub staged: u32,
}
impl Speculation {
    pub const EMPTY: Self = Self {
        drafts_at: 0,
        draft_input: 0,
        drafts: [0; 2],
        draft_count: 0,
        kept_at: 0,
        kept: [0; 3],
        keep: 0,
        previous: 0,
        staged_at: 0,
        staged: 0,
    };
    pub fn cached(&self, position: u32, input: u32) -> Option<u32> {
        let offset = position.checked_sub(self.kept_at)?;
        if offset == 0 || offset >= self.keep || input != self.kept[offset as usize - 1] {
            return None;
        }
        Some(self.kept[offset as usize])
    }
    pub fn proposals(&self, position: u32, input: u32) -> &[u32] {
        if position != self.drafts_at || input != self.draft_input {
            return &[];
        }
        &self.drafts[..self.draft_count as usize]
    }
}
#[cfg(test)]
mod tests {
    use super::Speculation;
    #[test]
    fn held_samples_follow_the_verified_prefix_and_exact_input() {
        let state = Speculation {
            kept_at: 10,
            kept: [21, 22, 23],
            keep: 3,
            drafts_at: 13,
            draft_input: 23,
            drafts: [24, 25],
            draft_count: 2,
            ..Speculation::EMPTY
        };
        assert_eq!(state.cached(10, 20), None);
        assert_eq!(state.cached(11, 21), Some(22));
        assert_eq!(state.cached(12, 22), Some(23));
        assert_eq!(state.cached(12, 99), None);
        assert_eq!(state.cached(13, 23), None);
        assert_eq!(state.proposals(13, 23), &[24, 25]);
        assert!(state.proposals(14, 23).is_empty());
        assert!(state.proposals(13, 99).is_empty());
        assert_eq!(Speculation::EMPTY.cached(11, 21), None);
    }
}
