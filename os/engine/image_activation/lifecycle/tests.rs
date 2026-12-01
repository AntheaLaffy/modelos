// SPDX-License-Identifier: MIT
//! Host-test constructors and setters for `Retained` and `Completed`.
use super::{Completed, Retained, Wake};
use alloc::vec::Vec;

impl Retained {
    pub(crate) fn evicted_fixture(wakes: Vec<Wake>) -> Self {
        Self {
            slots: wakes
                .into_iter()
                .map(|wake| Completed {
                    instance: wake.image.instance().unwrap(),
                    upload: wake.upload,
                    unbound: wake.channel.is_none(),
                    channel: wake.channel,
                    growth: wake.growth,
                    state_tokens: wake.state_tokens,
                    ..Completed::deferred(wake.image, wake.source, 0, 0, wake.next)
                })
                .collect(),
            suspended: Vec::new(),
            waking: Vec::new(),
            refused: None,
        }
    }
}
