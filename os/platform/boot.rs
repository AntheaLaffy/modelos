// SPDX-License-Identifier: MIT
//! Boot glue: the ordered stages of one role boot and where a failed boot
//! stopped. Device access belongs to `os/dev`; policy and request handling to
//! `os/engine` and `os/server`.

/// The stages of one boot, in order. `image_metadata` reads the Image's own
/// header; `gpu_boot_restore` puts the device in the state the Image expects;
/// `native_acceptance` proves the Image holds a whole-model engine rather than
/// components; `text_owner` starts the text component and the owner loop.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    ImageMetadata,
    GpuBootRestore,
    NativeAcceptance,
    TextOwner,
    Serving,
}

/// Where a boot got to.
#[derive(Clone, Copy)]
pub struct Boot {
    /// The stage now running. `None` until the first `enter`.
    pub stage: Option<Stage>,
    /// The stage that failed, if any.
    pub failed: Option<Stage>,
}

impl Boot {
    /// A boot that has started nothing yet.
    pub const fn new() -> Self {
        Self {
            stage: None,
            failed: None,
        }
    }
    /// Enter `stage`.
    pub fn enter(&mut self, stage: Stage) {
        self.stage = Some(stage);
    }
    /// Record a failure in the stage now running and keep it. A failure before
    /// any stage ran names the stage that was about to.
    pub fn fail(&mut self) {
        self.failed = Some(self.stage.unwrap_or(Stage::ImageMetadata));
    }
}

/// The disk the boot reads the Image from, as the `image_metadata` stage
/// needs it: the header page, the directory it names, and the disk's own
/// length. The read fills caller storage, so the stage allocates nothing.
pub trait ImageSource {
    /// The disk's length in bytes.
    fn capacity(&self) -> u64;
    /// Fill `out` with the bytes at `offset`, from the disk the Image is on.
    fn read(&mut self, offset: u64, out: &mut [u8]) -> crate::Result<()>;
}

/// One Image header page.
pub const PAGE_BYTES: usize = 4096;

#[cfg(test)]
#[path = "boot_tests.rs"]
mod tests;
