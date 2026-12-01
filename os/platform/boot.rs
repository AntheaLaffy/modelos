// SPDX-License-Identifier: MIT
//! Boot glue: whether one role boot is serving and whether it failed.
//! Device access belongs to `os/dev`; policy and request handling to
//! `os/engine` and `os/server`.

/// Where a boot got to: whether the owner loop is serving, and whether any
/// stage of the boot failed.
#[derive(Clone, Copy)]
pub struct Boot {
    pub serving: bool,
    pub failed: bool,
}

impl Boot {
    /// A boot that has started nothing yet.
    pub const fn new() -> Self {
        Self {
            serving: false,
            failed: false,
        }
    }
    /// Record a failure in the stage now running and keep it.
    pub fn fail(&mut self) {
        self.failed = true;
    }
}

/// One Image header page.
pub const PAGE_BYTES: usize = 4096;

#[cfg(test)]
#[path = "boot_tests.rs"]
mod tests;
