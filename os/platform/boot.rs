// SPDX-License-Identifier: MIT
//! Boot glue: the ordered stages of one role boot, and the cores it owns.
//!
//! The platform adapts the Linux-source role entry to this runtime. It does
//! three things and nothing else: it names the boot stages in the order they
//! must run, it decides which cores the owner and the CPU workers take, and it
//! reports where a failed boot stopped. Device access belongs to `os/dev`;
//! policy and request handling to `os/engine` and `os/server`.
//!
//! A stage is a step of the boot, not a task: each one runs to completion in
//! order, and a failure names the stage it happened in rather than returning a
//! bare status.

/// The stages of one boot, in order. `image_metadata` reads the Image's own
/// header; `gpu_boot_restore` puts the device in the state the Image expects;
/// `native_acceptance` proves the Image holds a whole-model engine rather than
/// components; `text_owner` starts the text component and the owner loop.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Stage {
    ImageMetadata,
    GpuBootRestore,
    NativeAcceptance,
    TextOwner,
    Serving,
}

impl Stage {
    /// Every stage, in the order a boot takes them.
    pub const ALL: [Self; 5] = [
        Self::ImageMetadata,
        Self::GpuBootRestore,
        Self::NativeAcceptance,
        Self::TextOwner,
        Self::Serving,
    ];
    /// The name this stage is reported under, unchanged from the C boot log so
    /// an existing log reader keeps working.
    pub const fn name(self) -> &'static str {
        match self {
            Self::ImageMetadata => "image_metadata",
            Self::GpuBootRestore => "gpu_boot_restore",
            Self::NativeAcceptance => "native_acceptance",
            Self::TextOwner => "text_owner",
            Self::Serving => "serving",
        }
    }
}

/// Where a boot got to. `started` is the boot's first timestamp, so every
/// elapsed figure is measured from the same origin.
#[derive(Clone, Copy)]
pub struct Boot {
    /// The boot's first timestamp; every elapsed figure counts from it.
    pub started: u64,
    /// The stage now running. `None` until the first `enter`, so that the
    /// first stage of `Stage::ALL` is the one a boot actually starts.
    pub stage: Option<Stage>,
    /// The timestamp of the last stage entry or failure.
    pub stage_at: u64,
    /// The stage that failed, if any.
    pub failed: Option<Stage>,
}

impl Boot {
    /// A boot that has started nothing yet at `now`.
    pub const fn new(now: u64) -> Self {
        Self {
            started: now,
            stage: None,
            stage_at: now,
            failed: None,
        }
    }
    /// Time in the stage now running.
    pub fn elapsed(&self, now: u64) -> u64 {
        now.saturating_sub(self.stage_at)
    }
    /// Time since the boot began.
    pub fn total(&self, now: u64) -> u64 {
        now.saturating_sub(self.started)
    }
    /// Enter `stage`. A stage may only move forward: a boot that re-entered an
    /// earlier stage would run its work twice over live state.
    pub fn enter(&mut self, stage: Stage, now: u64) -> core::result::Result<(), BootError> {
        if self.failed.is_some() {
            return Err(BootError::AlreadyFailed);
        }
        if let Some(current) = self.stage {
            if stage <= current {
                return Err(BootError::OutOfOrder {
                    from: current,
                    to: stage,
                });
            }
        }
        self.stage = Some(stage);
        self.stage_at = now;
        Ok(())
    }
    /// Record a failure in the stage now running and keep it.
    pub fn fail(&mut self, now: u64) -> Stage {
        // A failure before any stage ran names the stage that was about to.
        let stage = self.stage.unwrap_or(Stage::ImageMetadata);
        self.failed = Some(stage);
        self.stage_at = now;
        stage
    }
    /// The stage a boot stopped in, for the error line a log reader looks for.
    pub fn stopped(&self) -> Option<Stage> {
        self.failed
    }
}


/// The disk the boot reads the Image from, as the `image_metadata` stage
/// needs it: the header page, the directory it names, and the disk's own
/// length.
///
/// A trait rather than a concrete device because the stage runs before any
/// controller is owned: the platform brings the disk up, then hands the boot
/// this view. The read fills caller storage, so the stage allocates nothing.
pub trait ImageSource {
    /// The disk's length in bytes.
    fn capacity(&self) -> u64;
    /// Fill `out` with the bytes at `offset`, from the disk the Image is on.
    fn read(&mut self, offset: u64, out: &mut [u8]) -> crate::Result<()>;
}

/// An Image parse failure as a step result, keeping its class: a field that
/// failed admission, a format this build does not read, a span that is absent,
/// an identity that disagrees with its mapping, or a partition not on the disk.
fn image_error(error: crate::image::Error) -> crate::Error {
    match error {
        crate::image::Error::Invalid => crate::Error::Invalid,
        crate::image::Error::Unsupported => crate::Error::Engine,
        crate::image::Error::Missing => crate::Error::State,
        crate::image::Error::Stale => crate::Error::Stale,
        crate::image::Error::NoDevice => crate::Error::State,
    }
}

/// The `image_metadata` stage over a disk: read the header page, then the
/// directory it names, then create the Instance.
///
/// The header page is the first 4 KiB of the disk, and the directory is
/// wherever the header says it is; both are read into caller storage, which
/// is why this takes the two buffers. The Image's own words are then the
/// only input: no context, no measurement.
///
/// # Safety
/// `page` is at least 4096 bytes and both buffers stay live through the
/// call; `create_image` keeps nothing past it.
pub unsafe fn create_image_from<S: ImageSource>(
    source: &mut S,
    page: &mut [u8; PAGE_BYTES],
    directory: &mut [u8],
) -> crate::Result<(u64, [u8; 256])> {
    let disk_bytes = source.capacity();
    source.read(0, page)?;
    // The header names the directory's offset and length; those are the only
    // words needed to read it.
    let header = crate::image::NativeHeader::parse(page, disk_bytes).map_err(image_error)?;
    let range = header.directory();
    if range.bytes as usize > directory.len() {
        return Err(crate::Error::Capacity);
    }
    source.read(range.offset, &mut directory[..range.bytes as usize])?;
    create_image(page, &directory[..range.bytes as usize], disk_bytes, crate::Policy::Deadline)
}

/// One Image header page.
pub const PAGE_BYTES: usize = 4096;

/// The `image_metadata` stage: what one Image says about itself, and the
/// Instance the boot creates from it.
///
/// The boot reads three things from the disk - the header page, the
/// directory it names, and the disk's own length - and those are every word
/// an Instance needs. No context is created and nothing is measured: the
/// envelope, the name and the format are the Image's own declarations.
///
/// # Safety
/// `page` and `directory` are the live, mapped bytes the disk read filled,
/// and they stay readable through the call.
pub unsafe fn create_image(
    page: &[u8],
    directory: &[u8],
    disk_bytes: u64,
    policy: crate::Policy,
) -> crate::Result<(u64, [u8; 256])> {
    let header = crate::image::NativeHeader::parse(page, disk_bytes).map_err(image_error)?;
    let bound = header.bind(directory).map_err(image_error)?;
    let envelope = bound.envelope().map_err(image_error)?;
    let name = bound.name().map_err(image_error)?;
    // The server's text binding is initialized in one place, by the
    // server root port the startup owner calls, which
    // runs for the Image a boot actually selects. A second copy here would
    // rebind the same component over the first, and only for the Images this
    // function happens to parse.
    let id = crate::engine::owner::create_from_image(&envelope, name, disk_bytes, policy)
        .map_err(|_| crate::Error::Invalid)?;
    let mut recorded = [0u8; 256];
    recorded[..name.len()].copy_from_slice(name);
    Ok((id, recorded))
}

/// Why a stage could not be entered. The stage a boot stopped in is `Boot::stopped`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BootError {
    /// A stage was entered after one at or past it.
    OutOfOrder {
        /// The stage the boot had reached.
        from: Stage,
        /// The stage a caller tried to enter.
        to: Stage,
    },
    /// The boot already failed; later stages are not attempted.
    AlreadyFailed,
}

/// The cores one boot owns. The owner takes one core exclusively and the CPU
/// workers take the rest of the set; no core is shared with the host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cores {
    /// The lowest core in the set.
    pub first: u32,
    /// How many consecutive cores the set holds; never zero.
    pub count: u32,
}

impl Cores {
    /// `count` cores starting at `first`, or an error when the set is empty.
    pub const fn new(first: u32, count: u32) -> core::result::Result<Self, CoreError> {
        if count == 0 {
            return Err(CoreError::None);
        }
        match first.checked_add(count) {
            Some(_) => Ok(Self { first, count }),
            None => Err(CoreError::Overflow),
        }
    }
    /// The owner's core: the first one, so the workers never take it.
    pub const fn owner(&self) -> u32 {
        self.first
    }
    /// The worker cores: the rest of the set, empty when the owner has it all.
    pub const fn workers(&self) -> Cores {
        if self.count <= 1 {
            Cores {
                first: self.first,
                count: 0,
            }
        } else {
            Cores {
                first: self.first + 1,
                count: self.count - 1,
            }
        }
    }
    /// One core in the set by ordinal.
    pub const fn at(&self, index: u32) -> Option<u32> {
        if index < self.count {
            Some(self.first + index)
        } else {
            None
        }
    }
    /// Whether `core` belongs to the set.
    pub const fn holds(&self, core: u32) -> bool {
        core >= self.first && core < self.first + self.count
    }
}

/// Why a core set could not be formed: an empty set, or a range past `u32::MAX`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CoreError {
    /// The set names no core, so no worker could run in it.
    None,
    /// `first + count` passed `u32::MAX`.
    Overflow,
}

/// The CPU fixtures the launcher boots with, by name. A CPU fixture runs the
/// same Image without a device, so its core count is its own.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fixture {
    /// The smallest set that boots the control plane and serves HTTP.
    Small,
    /// The set an Expert offload run starts from.
    Offload,
    /// The set a CPU-only run takes its workers from.
    CpuOnly,
}

impl Fixture {
    /// The core count this fixture boots with, host fixtures included.
    pub const fn cores(self) -> u32 {
        match self {
            Self::Small => 8,
            Self::Offload => 20,
            Self::CpuOnly => 8,
        }
    }
    /// The launcher's name for this fixture.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Offload => "offload",
            Self::CpuOnly => "cpu-only",
        }
    }
    /// A fixture by name, which is how the launcher passes it.
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "small" => Some(Self::Small),
            "offload" => Some(Self::Offload),
            "cpu-only" => Some(Self::CpuOnly),
            _ => None,
        }
    }
}

#[cfg(test)]
#[path = "boot_tests.rs"]
mod tests;