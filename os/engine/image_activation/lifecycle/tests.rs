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
                    image: wake.image,
                    source: wake.source,
                    body: None,
                    upload: wake.upload,
                    code: None,
                    graph: None,
                    resources: None,
                    acceptance: None,
                    unbound: wake.channel.is_none(),
                    channel: wake.channel,
                    returned: None,
                    evicting_ram: false,
                    wake_ram: 0,
                    hold_yielded: false,
                    shrinking: None,
                    pressure: false,
                    yielded_for: None,
                    yield_draining: false,
                    retiring: false,
                    released_meta: None,
                    growth: wake.growth,
                    growing: false,
                    state_tokens: wake.state_tokens,
                    growth_attempt: None,
                    growth_wait: None,
                    operation: None,
                    next: wake.next,
                })
                .collect(),
            suspended: Vec::new(),
            waking: Vec::new(),
            refused: None,
        }
    }
}
