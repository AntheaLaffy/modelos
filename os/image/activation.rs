// SPDX-License-Identifier: MIT
//! Activation is an owner-built Step, not a second polling loop in Image.
//! This plan contains disk ranges; Memory reserves their destinations and the
//! Engine posts the Move/Program/state Ops on its existing devices.
use super::{FileRange, NativeHeader};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadKind {
    Weights,
    Rotary,
    Programs,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Load {
    pub kind: LoadKind,
    pub source: FileRange,
}
#[derive(Clone, Copy)]
pub struct ActivationPlan {
    header: NativeHeader,
}
impl ActivationPlan {
    pub fn new(header: NativeHeader) -> Self {
        Self { header }
    }
    pub fn loads(&self) -> [Load; 3] {
        [
            Load {
                kind: LoadKind::Weights,
                source: self.header.weights(),
            },
            Load {
                kind: LoadKind::Rotary,
                source: self.header.rotary(),
            },
            Load {
                kind: LoadKind::Programs,
                source: self.header.programs(),
            },
        ]
    }
    pub fn header(&self) -> NativeHeader {
        self.header
    }
}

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
pub struct GraphActivation<'a, 'image> {
    directory: &'a super::Directory<'image>,
    programs: super::BootSegment,
    initializer: super::BootSegment,
    source_device: u32,
    loads: u32,
    sources: super::Sources<'image>,
}
impl<'a, 'image> GraphActivation<'a, 'image> {
    pub fn new(
        source: super::ModelSource,
        directory: &'a super::Directory<'image>,
        metadata_capacity: u64,
        source_capacity: u64,
    ) -> Result<Self, i32> {
        let super::ModelSource::Graph {
            programs,
            initializer,
            source_device,
        } = source
        else {
            return Err(-22);
        };
        let end = |s: super::BootSegment| {
            s.sector
                .checked_mul(512)
                .and_then(|base| base.checked_add(s.bytes))
                .ok_or(-22)
        };
        let sources = super::Sources::parse(directory.part(super::Part::Catalogue)?.ok_or(-22)?)?;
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
            return Err(-22);
        }
        let loads = directory
            .program_banks()
            .checked_add(directory.tensors.spans())
            .and_then(|n| n.checked_add(directory.controls().spans()))
            .ok_or(-22)?;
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
    fn read(segment: super::BootSegment, offset: u64, bytes: u64) -> Result<GraphSource, i32> {
        if bytes == 0 || offset > segment.bytes || bytes > segment.bytes - offset {
            return Err(-22);
        }
        let offset = segment
            .sector
            .checked_mul(512)
            .and_then(|n| n.checked_add(offset))
            .ok_or(-22)?;
        offset.checked_add(bytes).ok_or(-22)?;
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
    ) -> Result<GraphLoad, i32> {
        let span = tensors.initialization(index)?;
        let bank = (0..tensors.banks())
            .find(|&i| {
                tensors
                    .bank(i)
                    .is_ok_and(|b| index >= b.first && index - b.first < b.count)
            })
            .ok_or(-22)?;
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
            destination_offset: span.offset,
            bytes: span.bytes,
            source,
        })
    }
    /// Each bank reservation/alias comes from directory(), and each load is
    /// an existing disk/zero/DMA Op at that bank's owner-reserved offset. Gaps
    /// stay uninitialized, not implicitly zero or safe to read. The enclosing
    /// activation owns all reservations and waits for every real final fence.
    pub fn load(&self, index: u32) -> Result<GraphLoad, i32> {
        if index >= self.loads {
            return Err(-22);
        }
        let programs = self.directory.program_banks();
        if index < programs {
            let bank = self.directory.bank(index)?;
            return Ok(GraphLoad {
                bank: GraphBank::Program(index),
                destination_offset: 0,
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
