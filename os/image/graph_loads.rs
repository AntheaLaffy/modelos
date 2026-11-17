// SPDX-License-Identifier: MIT
//! Checked Graph bank load descriptions. These contain no I/O, owner loop,
//! allocation or Ready publication; the one Image activation consumes them.
use super::{Error, Result};
use super::FileRange;
/// Bank identities are local to the selected Image, never physical addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphBank {
    Program(u32),
    Tensor(u32),
    Control(u32),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphSource {
    Zero,
    Disk {
        device: u32,
        range: FileRange,
    },
    /// Through the SAME read-only ExtentQueue, never a raw namespace offset.
    LogicalDisk {
        device: u32,
        range: FileRange,
    },
}
/// Bank bases in a class arena are 2 MiB aligned, so a bank maps at its own
/// alias VA with 2 MiB leaves.
pub const BANK_ALIGN: u64 = 2 << 20;
/// Bytes kept free after each bank. A disk read covers whole sectors, so up
/// to 511 bytes past a span's end, and up to 504 before the next span's start,
/// receive the source's neighbouring bytes.
pub const BANK_GAP: u64 = 1024;
/// Where bank `bank` of `tensors` starts in its class arena.
///
/// A bank's span offsets are relative to the bank itself (every bank of the
/// shipped Image starts at 0), so banks sit one after another in index order:
/// the first after one `BANK_ALIGN` of front room, each later one at the next
/// `BANK_ALIGN` boundary at least `BANK_GAP` past the previous bank's end.
pub fn bank_base(tensors: &super::Tensors<'_>, bank: u32) -> Result<u64> {
    if bank >= tensors.banks() {
        return Err(Error::Invalid);
    }
    let mut base = BANK_ALIGN;
    for i in 0..bank {
        base = base
            .checked_add(tensors.bank(i)?.bytes)
            .and_then(|n| n.checked_add(BANK_GAP + BANK_ALIGN - 1))
            .map(|n| n & !(BANK_ALIGN - 1))
            .ok_or(Error::Invalid)?;
    }
    Ok(base)
}
/// Where program bank `bank` starts in the program class arena, by the same
/// rule as `bank_base`. A template's QMDs address code inside these banks at
/// their alias VAs, so each bank must be page placed to be mapped there.
pub fn program_base(directory: &super::Directory<'_>, bank: u32) -> Result<u64> {
    if bank >= directory.program_banks() {
        return Err(Error::Invalid);
    }
    let mut base = BANK_ALIGN;
    for i in 0..bank {
        base = base
            .checked_add(directory.bank(i)?.bytes)
            .and_then(|n| n.checked_add(BANK_GAP + BANK_ALIGN - 1))
            .map(|n| n & !(BANK_ALIGN - 1))
            .ok_or(Error::Invalid)?;
    }
    Ok(base)
}
/// The class arena's extent: the last bank's end and its gap.
pub fn class_extent(tensors: &super::Tensors<'_>) -> Result<u64> {
    let banks = tensors.banks();
    if banks == 0 {
        return Ok(0);
    }
    bank_base(tensors, banks - 1)?
        .checked_add(tensors.bank(banks - 1)?.bytes)
        .and_then(|n| n.checked_add(BANK_GAP))
        .ok_or(Error::Invalid)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphLoad {
    pub bank: GraphBank,
    pub destination_offset: u64,
    pub bytes: u64,
    pub source: GraphSource,
}
/// Source/initialization view consumed by the ONE Engine activation Step.
/// Counts come from the Image; no fixed bank array, allocation, DMA/IO submit
/// loop or Ready publication. Actual device capacity/identity/read-only leases,
/// payload CRCs and the initialization/mapping/Program fences belong to that
/// Step. Parsing the directory or constructing this plan proves none of them.
pub struct GraphLoads<'a, 'image> {
    directory: &'a super::Directory<'image>,
    programs: super::BootSegment,
    initializer: super::BootSegment,
    source_device: u32,
    loads: u32,
    sources: super::Sources<'image>,
}
impl<'a, 'image> GraphLoads<'a, 'image> {
    pub fn new(
        source: super::ModelSource,
        directory: &'a super::Directory<'image>,
        metadata_capacity: u64,
        source_capacity: u64,
    ) -> Result<Self> {
        let super::ModelSource::Graph {
            programs,
            initializer,
            source_device,
        } = source
        else {
            return Err(Error::Invalid);
        };
        let end = |s: super::BootSegment| {
            s.sector
                .checked_mul(512)
                .and_then(|base| base.checked_add(s.bytes))
                .ok_or(Error::Invalid)
        };
        let sources = super::Sources::parse(directory.part(super::Part::Catalogue)?.ok_or(Error::Invalid)?)?;
        let pe = end(programs)?;
        let ie = end(initializer)?;
        if programs.kind != 7
            || initializer.kind != 8
            || programs.device == 0
            || programs.device != initializer.device
            || source_device == 0
            || source_device == programs.device
            || programs.physical != 0
            || initializer.physical != 0
            || programs.source_device != 0
            || initializer.source_device != source_device
            || programs.sector == 0
            || initializer.sector == 0
            || programs.bytes == 0
            || programs.bytes & 511 != 0
            || initializer.bytes & 511 != 0
            || programs.bytes != directory.program_bytes()
            || initializer.bytes != directory.initializer_bytes()
            || source_capacity != sources.capacity()
            || sources.logical_bytes() != directory.tensors.pack_bytes()
            || pe > metadata_capacity
            || ie > metadata_capacity
            || programs.sector * 512 < ie && initializer.sector * 512 < pe
        {
            return Err(Error::Invalid);
        }
        let loads = directory
            .program_banks()
            .checked_add(directory.tensors.spans())
            .and_then(|n| n.checked_add(directory.controls().spans()))
            .ok_or(Error::Invalid)?;
        Ok(Self {
            directory,
            programs,
            initializer,
            source_device,
            loads,
            sources,
        })
    }
    pub fn sources(&self) -> &super::Sources<'image> {
        &self.sources
    }
    pub fn source(&self) -> super::ModelSource {
        super::ModelSource::Graph {
            programs: self.programs,
            initializer: self.initializer,
            source_device: self.source_device,
        }
    }
    pub fn directory(&self) -> &'a super::Directory<'image> {
        self.directory
    }
    pub fn load_count(&self) -> u32 {
        self.loads
    }
    fn read(segment: super::BootSegment, offset: u64, bytes: u64) -> Result<GraphSource> {
        if bytes == 0 || offset > segment.bytes || bytes > segment.bytes - offset {
            return Err(Error::Invalid);
        }
        let offset = segment
            .sector
            .checked_mul(512)
            .and_then(|n| n.checked_add(offset))
            .ok_or(Error::Invalid)?;
        offset.checked_add(bytes).ok_or(Error::Invalid)?;
        Ok(GraphSource::Disk {
            device: segment.device,
            range: FileRange { offset, bytes },
        })
    }
    fn tensor(
        &self,
        tensors: &super::Tensors<'_>,
        index: u32,
        control: bool,
    ) -> Result<GraphLoad> {
        let span = tensors.initialization(index)?;
        let bank = (0..tensors.banks())
            .find(|&i| {
                tensors
                    .bank(i)
                    .is_ok_and(|b| index >= b.first && index - b.first < b.count)
            })
            .ok_or(Error::Invalid)?;
        let source = match span.source {
            super::Initialization::Zero => GraphSource::Zero,
            super::Initialization::Payload(offset) => {
                Self::read(self.initializer, offset, span.bytes)?
            }
            super::Initialization::Source(offset) => {
                // Source offsets are logical. The same admitted catalogue
                // supplies the existing read-only ExtentQueue's physical map.
                GraphSource::LogicalDisk {
                    device: self.source_device,
                    range: FileRange {
                        offset,
                        bytes: span.bytes,
                    },
                }
            }
        };
        Ok(GraphLoad {
            bank: if control {
                GraphBank::Control(bank)
            } else {
                GraphBank::Tensor(bank)
            },
            // The span's offset is inside its own bank.
            destination_offset: bank_base(tensors, bank)?
                .checked_add(span.offset)
                .ok_or(Error::Invalid)?,
            bytes: span.bytes,
            source,
        })
    }
    /// Each bank reservation/alias comes from directory(), and each load is
    /// an existing disk/zero/DMA Op at that bank's owner-reserved offset. Gaps
    /// stay uninitialized, not implicitly zero or safe to read. The enclosing
    /// activation owns all reservations and waits for every real final fence.
    pub fn load(&self, index: u32) -> Result<GraphLoad> {
        if index >= self.loads {
            return Err(Error::Invalid);
        }
        let programs = self.directory.program_banks();
        if index < programs {
            let bank = self.directory.bank(index)?;
            return Ok(GraphLoad {
                bank: GraphBank::Program(index),
                // Each program bank has its own page-aligned base, so it can
                // be mapped in place at its alias VA.
                destination_offset: program_base(self.directory, index)?,
                bytes: bank.bytes,
                source: Self::read(self.programs, bank.source, bank.bytes)?,
            });
        }
        let index = index - programs;
        if index < self.directory.tensors.spans() {
            self.tensor(&self.directory.tensors, index, false)
        } else {
            self.tensor(
                self.directory.controls(),
                index - self.directory.tensors.spans(),
                true,
            )
        }
    }
}
