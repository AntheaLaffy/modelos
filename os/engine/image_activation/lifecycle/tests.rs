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
                    shedding: false,
                                    copy_fixture: None,
                    operation: None,
                    last: None,
                    next: wake.next,
                })
                .collect(),
            suspended: Vec::new(),
            waking: Vec::new(),
            refused: None,
        }
    }
    /// The RAM an evicted owner's wake needs back, as `evict_ram` measures
    /// it, for the RAM budget's host tests.
    pub(crate) fn pressure_fixture(&mut self, instance: u64) {
        self.slots
            .iter_mut()
            .find(|o| o.instance == instance)
            .unwrap()
            .pressure = true;
    }
    pub(crate) fn hold_fixture(&mut self, instance: u64, bytes: u64) {
        for owner in self.slots.iter_mut().filter(|o| o.instance == instance) {
            owner.wake_ram = bytes;
        }
    }
    /// A host test's native body copy for `instance`: `copy` stands for
    /// the weights' staging its body keeps, `need` for the RAM its whole
    /// body reads into.
    pub(crate) fn copy_fixture(
        &mut self,
        instance: u64,
        copy: crate::memory::MemoryRegion<crate::memory::CoherentRam>,
        need: u64,
    ) {
        if let Some(owner) = self.slots.iter_mut().find(|o| o.instance == instance) {
            owner.copy_fixture = Some((Some(copy), need));
        }
    }
    /// A host test's growth of `instance` that found no backing for
    /// `tokens` and `bytes`, as `Completed::poll` records one.
    pub(crate) fn growth_fixture(&mut self, instance: u64, tokens: u32, bytes: u64) {
        for owner in self.slots.iter_mut().filter(|o| o.instance == instance) {
            owner.growth_wait = Some((tokens, bytes));
        }
    }
    /// A host test's park of `instance`, with no stage to retire: whether
    /// it evicts (`park_evicts`), and then what the eviction measures its
    /// wake needs back (`evict_ram`), the copy going with the body.
    pub(crate) fn park_fixture(&mut self, instance: u64) -> bool {
        let Some(owner) = self.slots.iter_mut().find(|o| o.instance == instance) else {
            return false;
        };
        if !owner.park_evicts() {
            return false;
        }
        owner.wake_ram = owner.ram_held();
        owner.copy_fixture = None;
        true
    }
    pub(crate) fn yield_reservation_fixture(&mut self, instance: u64, waiter: u64) {
        self.slots
            .iter_mut()
            .find(|o| o.instance == instance)
            .unwrap()
            .yielded_for = Some(waiter);
    }
}
