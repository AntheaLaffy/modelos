// SPDX-License-Identifier: MIT
//! Host-test construction of the retained table from its original residents.
use super::{Retained, Resident};
use alloc::vec::Vec;
impl Retained {
    pub(crate) fn evicted_fixture(mut slots: Vec<Resident>) -> Self {
        for owner in &mut slots {
            owner.unbound = owner.channel.is_none();
        }
        Self { slots, waking: Vec::new(), refused: None }
    }
}
