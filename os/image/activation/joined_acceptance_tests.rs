// SPDX-License-Identifier: MIT
//! Framed activation fixture for the cold owner tests.
use super::{Activation, Phase};

impl Activation {
    /// A framed activation that has read its Image and names Instance
    /// `instance`, for the engine owner's park and wake tests.
    pub(crate) unsafe fn done_fixture(&self, instance: u64) {
        (*self.state).instance = Some(instance);
        (*self.state).phase = Phase::Done;
    }
}
