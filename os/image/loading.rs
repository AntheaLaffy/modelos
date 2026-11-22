// SPDX-License-Identifier: MIT
//! Image source and staging descriptors for the existing activation owners.
//! These pure views allocate, read, map, submit and publish nothing.
use super::{
    BootCatalogue, BootSegment, Directory, FileRange, Initialization, ModelSource, NativeHeader,
    NativePart, Part, Sources, Tensors,
};
use super::{Error as ImageError, Result as ImageResult};
use crate::{Error, Result};

/// Walk supported source formats in catalogue order, independent of ordinals,
/// names, Image keys or checkpoint geometry. Both formats the catalogue can
/// produce are supported: a native Image and a graph Image sit on a disk the
/// same way, and the activation reads the header before it asks which.
/// Unsupported formats stay unbound.
#[derive(Default)]
pub struct NativeSources {
    next: u32,
}
impl NativeSources {
    pub const fn new() -> Self {
        Self { next: 0 }
    }
    pub fn count(catalogue: &BootCatalogue<'_>) -> Result<usize> {
        let mut count = 0usize;
        for index in 0..catalogue.model_count() {
            if matches!(
                catalogue.model(index).map_err(|_| Error::Invalid)?,
                ModelSource::Native { .. } | ModelSource::Graph { .. }
            ) {
                count = count.checked_add(1).ok_or(Error::Capacity)?;
            }
        }
        Ok(count)
    }
    /// Select the next supported source exactly once; never reopen the first.
    pub fn next(&mut self, catalogue: &BootCatalogue<'_>) -> Result<Option<(u32, ModelSource)>> {
        while self.next < catalogue.model_count() {
            let index = self.next;
            let source = catalogue.model(index).map_err(|_| Error::Invalid)?;
            self.next += 1;
            if matches!(
                source,
                ModelSource::Native { .. } | ModelSource::Graph { .. }
            ) {
                return Ok(Some((index, source)));
            }
        }
        Ok(None)
    }
}

/// Logical source composition for the existing reader/upload owners. Opaque
/// weights use the hardware large-page leaf span; parsed parts stay whole.
pub struct StagingRanges {
    whole: FileRange,
    chunk: u64,
}
impl StagingRanges {
    pub fn new(kind: NativePart, whole: FileRange) -> Result<Self> {
        if whole.bytes == 0 || whole.offset.checked_add(whole.bytes).is_none() {
            return Err(Error::Invalid);
        }
        let chunk = if kind == NativePart::Weights {
            crate::gpu::page_tables::backing_geometry().span
        } else {
            whole.bytes
        };
        Ok(Self { whole, chunk })
    }
    pub fn len(&self) -> Result<usize> {
        usize::try_from(self.whole.bytes.div_ceil(self.chunk)).map_err(|_| Error::Capacity)
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn get(&self, index: usize) -> Result<FileRange> {
        let offset = (index as u64)
            .checked_mul(self.chunk)
            .filter(|n| *n < self.whole.bytes)
            .ok_or(Error::Invalid)?;
        Ok(FileRange {
            offset: self
                .whole
                .offset
                .checked_add(offset)
                .ok_or(Error::Capacity)?,
            bytes: (self.whole.bytes - offset).min(self.chunk),
        })
    }
    /// Position one fenced piece in its complete logical GPU target.
    pub fn destination(whole: FileRange, piece: FileRange) -> Result<u64> {
        let offset = piece
            .offset
            .checked_sub(whole.offset)
            .ok_or(Error::Invalid)?;
        if piece.bytes == 0
            || offset
                .checked_add(piece.bytes)
                .is_none_or(|n| n > whole.bytes)
        {
            return Err(Error::Invalid);
        }
        Ok(offset)
    }
}

/// Bank identities are local to the selected Image, never physical addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadBank {
    Program(u32),
    Tensor(u32),
    Control(u32),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadSource {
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
pub fn bank_base(tensors: &Tensors<'_>, bank: u32) -> ImageResult<u64> {
    if bank >= tensors.banks() {
        return Err(ImageError::Invalid);
    }
    let mut base = BANK_ALIGN;
    for i in 0..bank {
        base = base
            .checked_add(tensors.bank(i)?.bytes)
            .and_then(|n| n.checked_add(BANK_GAP + BANK_ALIGN - 1))
            .map(|n| n & !(BANK_ALIGN - 1))
            .ok_or(ImageError::Invalid)?;
    }
    Ok(base)
}
/// Where program bank `bank` starts in the program class arena, by the same
/// rule as `bank_base`. A template's QMDs address code inside these banks at
/// their alias VAs, so each bank must be page placed to be mapped there.
pub fn program_base(directory: &Directory<'_>, bank: u32) -> ImageResult<u64> {
    if bank >= directory.program_banks() {
        return Err(ImageError::Invalid);
    }
    let mut base = BANK_ALIGN;
    for i in 0..bank {
        base = base
            .checked_add(directory.bank(i)?.bytes)
            .and_then(|n| n.checked_add(BANK_GAP + BANK_ALIGN - 1))
            .map(|n| n & !(BANK_ALIGN - 1))
            .ok_or(ImageError::Invalid)?;
    }
    Ok(base)
}
/// The class arena's extent: the last bank's end and its gap.
pub fn class_extent(tensors: &Tensors<'_>) -> ImageResult<u64> {
    let banks = tensors.banks();
    if banks == 0 {
        return Ok(0);
    }
    bank_base(tensors, banks - 1)?
        .checked_add(tensors.bank(banks - 1)?.bytes)
        .and_then(|n| n.checked_add(BANK_GAP))
        .ok_or(ImageError::Invalid)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLoad {
    pub bank: LoadBank,
    pub destination_offset: u64,
    pub bytes: u64,
    pub source: LoadSource,
}
/// Source/initialization view consumed by the ONE Engine activation Step.
/// Counts come from the Image; no fixed bank array, allocation, DMA/IO submit
/// loop or Ready publication. Actual device capacity/identity/read-only leases,
/// payload CRCs and the initialization/mapping/Program fences belong to that
/// Step. Parsing the directory or constructing this plan proves none of them.
pub struct ImageLoads<'a, 'image> {
    directory: &'a Directory<'image>,
    programs: BootSegment,
    initializer: BootSegment,
    source_device: u32,
    loads: u32,
    sources: Sources<'image>,
}
impl<'a, 'image> ImageLoads<'a, 'image> {
    pub fn new(
        source: ModelSource,
        directory: &'a Directory<'image>,
        metadata_capacity: u64,
        source_capacity: u64,
    ) -> ImageResult<Self> {
        let ModelSource::Graph {
            programs,
            initializer,
            source_device,
        } = source
        else {
            return Err(ImageError::Invalid);
        };
        let end = |s: BootSegment| {
            s.sector
                .checked_mul(512)
                .and_then(|base| base.checked_add(s.bytes))
                .ok_or(ImageError::Invalid)
        };
        let sources = super::Sources::parse(
            directory
                .part(Part::Catalogue)?
                .ok_or(ImageError::Invalid)?,
        )?;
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
            return Err(ImageError::Invalid);
        }
        let loads = directory
            .program_banks()
            .checked_add(directory.tensors.spans())
            .and_then(|n| n.checked_add(directory.controls().spans()))
            .ok_or(ImageError::Invalid)?;
        Ok(Self {
            directory,
            programs,
            initializer,
            source_device,
            loads,
            sources,
        })
    }
    pub fn sources(&self) -> &Sources<'image> {
        &self.sources
    }
    pub fn source(&self) -> ModelSource {
        ModelSource::Graph {
            programs: self.programs,
            initializer: self.initializer,
            source_device: self.source_device,
        }
    }
    pub fn directory(&self) -> &'a Directory<'image> {
        self.directory
    }
    pub fn load_count(&self) -> u32 {
        self.loads
    }
    fn read(segment: BootSegment, offset: u64, bytes: u64) -> ImageResult<LoadSource> {
        if bytes == 0 || offset > segment.bytes || bytes > segment.bytes - offset {
            return Err(ImageError::Invalid);
        }
        let offset = segment
            .sector
            .checked_mul(512)
            .and_then(|n| n.checked_add(offset))
            .ok_or(ImageError::Invalid)?;
        offset.checked_add(bytes).ok_or(ImageError::Invalid)?;
        Ok(LoadSource::Disk {
            device: segment.device,
            range: FileRange { offset, bytes },
        })
    }
    fn tensor(&self, tensors: &Tensors<'_>, index: u32, control: bool) -> ImageResult<ImageLoad> {
        let span = tensors.initialization(index)?;
        let bank = (0..tensors.banks())
            .find(|&i| {
                tensors
                    .bank(i)
                    .is_ok_and(|b| index >= b.first && index - b.first < b.count)
            })
            .ok_or(ImageError::Invalid)?;
        let source = match span.source {
            Initialization::Zero => LoadSource::Zero,
            Initialization::Payload(offset) => Self::read(self.initializer, offset, span.bytes)?,
            Initialization::Source(offset) => {
                // Source offsets are logical. The same admitted catalogue
                // supplies the existing read-only ExtentQueue's physical map.
                LoadSource::LogicalDisk {
                    device: self.source_device,
                    range: FileRange {
                        offset,
                        bytes: span.bytes,
                    },
                }
            }
        };
        Ok(ImageLoad {
            bank: if control {
                LoadBank::Control(bank)
            } else {
                LoadBank::Tensor(bank)
            },
            // The span's offset is inside its own bank.
            destination_offset: bank_base(tensors, bank)?
                .checked_add(span.offset)
                .ok_or(ImageError::Invalid)?,
            bytes: span.bytes,
            source,
        })
    }
    /// Each bank reservation/alias comes from directory(), and each load is
    /// an existing disk/zero/DMA Op at that bank's owner-reserved offset. Gaps
    /// stay uninitialized, not implicitly zero or safe to read. The enclosing
    /// activation owns all reservations and waits for every real final fence.
    pub fn load(&self, index: u32) -> ImageResult<ImageLoad> {
        if index >= self.loads {
            return Err(ImageError::Invalid);
        }
        let programs = self.directory.program_banks();
        if index < programs {
            let bank = self.directory.bank(index)?;
            return Ok(ImageLoad {
                bank: LoadBank::Program(index),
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

/// A native Image's plan: the same shape a graph Image's plan has.
///
/// A native header names its payload as three extents — weights, rotary,
/// programs — and nothing aliases inside them, so each is ONE bank of its own
/// class: weights and rotary in the tensor arena, programs in the program
/// arena. That is what the native body already reads, a piece at a time; this
/// names it once, so one loader can read either format.
pub struct NativeLoads<'a> {
    header: NativeHeader,
    source: FileRange,
    loads: [ImageLoad; 3],
    covers: [FileRange; 3],
    _marker: core::marker::PhantomData<&'a ()>,
}
impl<'a> NativeLoads<'a> {
    pub fn new(header: NativeHeader, source: FileRange, disk_bytes: u64) -> ImageResult<Self> {
        if disk_bytes == 0 || source.bytes == 0 {
            return Err(ImageError::Invalid);
        }
        let parts = [header.weights(), header.rotary(), header.programs()];
        let banks = [
            LoadBank::Tensor(0),
            LoadBank::Tensor(1),
            LoadBank::Program(0),
        ];
        let mut loads = [ImageLoad {
            bank: LoadBank::Tensor(0),
            destination_offset: 0,
            bytes: 0,
            source: LoadSource::Zero,
        }; 3];
        // The three extents are the payload in order, each inside the Image,
        // and no pair of them overlaps: a native Image has no aliases inside
        // them, so each is one bank of its class.
        let mut previous = 0u64;
        for (index, (bank, part)) in banks.into_iter().zip(parts).enumerate() {
            let end = part
                .offset
                .checked_add(part.bytes)
                .ok_or(ImageError::Invalid)?;
            // A read covers whole sectors, so a bank's bytes are its extent
            // rounded out: the shipped 8B Image's programs end 288 bytes into
            // a sector. The plan's bank is the transfer, and `bytes` keeps the
            // extent a consumer names.
            let bank_bytes = part
                .bytes
                .checked_add(511)
                .map(|n| n & !511)
                .ok_or(ImageError::Invalid)?;
            if part.bytes == 0
                || part.offset < previous
                || end > disk_bytes
                || bank_bytes
                    .checked_add(part.offset)
                    .is_none_or(|n| n > disk_bytes)
            {
                return Err(ImageError::Invalid);
            }
            previous = end;
            loads[index] = ImageLoad {
                bank,
                destination_offset: BANK_ALIGN * (index as u64 + 1),
                bytes: bank_bytes,
                source: LoadSource::Disk {
                    device: 0,
                    range: part,
                },
            };
        }
        Ok(Self {
            header,
            source,
            loads,
            covers: parts,
            _marker: core::marker::PhantomData,
        })
    }
    pub fn header(&self) -> NativeHeader {
        self.header
    }
    pub fn source(&self) -> FileRange {
        self.source
    }
    pub fn load_count(&self) -> u32 {
        3
    }
    pub fn load(&self, index: u32) -> ImageResult<ImageLoad> {
        self.loads
            .get(index as usize)
            .copied()
            .ok_or(ImageError::Invalid)
    }
    /// The header extent load `index` covers, which is what a consumer asks
    /// for by `NativePart`.
    pub fn covers(&self, index: u32) -> ImageResult<FileRange> {
        self.covers
            .get(index as usize)
            .copied()
            .ok_or(ImageError::Invalid)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::super::NativeHeader;
    use super::{LoadBank, LoadSource, NativeLoads, BANK_ALIGN};
    use std::format;

    /// The shipped native 0.6B Image's header names its payload in three
    /// extents, and the one plan must name exactly those three, in order, at
    /// their own offsets — a plan that moved, merged or dropped one would
    /// fail here against the real Image rather than a fixture.
    #[test]
    fn a_native_image_plans_its_three_header_extents_in_order() {
        // The host's assets root, from `paths.toml`'s `local_nvme`. The
        // 8B Image's programs extent ends 288 bytes into a sector, so it pins
        // the rounded bank against a real Image as well as the 0.6B's plan.
        let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("a crate manifest has a parent")
            .join("paths.toml");
        let root = std::fs::read_to_string(&assets)
            .ok()
            .and_then(|text| {
                text.lines()
                    .find_map(|line| {
                        line.trim()
                            .strip_prefix("local_nvme")?
                            .trim()
                            .strip_prefix('=')
                    })
                    .map(|value| std::path::PathBuf::from(value.trim().trim_matches('"')))
            })
            .unwrap_or_else(|| std::path::PathBuf::from("/local-nvme"));
        for model in ["0.6b", "8b"] {
            let path = root.join("assets").join(format!(
                "qwen3-{model}-native-image-runtime-v3-r1/image.bin"
            ));
            plan_one(&path);
        }
    }

    fn plan_one(path: &std::path::Path) {
        let Ok(mut file) = std::fs::File::open(path) else {
            std::eprintln!("skipping: no Image at {}", path.display());
            return;
        };
        use std::io::{Read, Seek, SeekFrom};
        let bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
        let mut page = [0u8; 4096];
        if file.read_exact(&mut page).is_err() {
            panic!("the Image's first page is readable");
        }
        let header = NativeHeader::parse(&page, bytes).expect("the shipped header is admitted");
        let span = header.directory();
        let mut directory = std::vec![0u8; span.bytes as usize];
        file.seek(SeekFrom::Start(span.offset)).unwrap();
        file.read_exact(&mut directory).unwrap();
        let header = NativeHeader::parse(&page, bytes).unwrap();
        let loads = NativeLoads::new(header, span, bytes).expect("the shipped Image plans");
        let parts = [header.weights(), header.rotary(), header.programs()];
        let banks = [
            LoadBank::Tensor(0),
            LoadBank::Tensor(1),
            LoadBank::Program(0),
        ];
        assert_eq!(loads.load_count(), 3);
        for (index, (part, bank)) in parts.into_iter().zip(banks).enumerate() {
            let load = loads.load(index as u32).unwrap();
            assert_eq!(load.bank, bank, "extent {index} is its own class bank");
            assert_eq!(
                load.bytes,
                (part.bytes + 511) & !511,
                "a read covers whole sectors; the extent itself stays in `covers`"
            );
            assert_eq!(
                load.destination_offset,
                BANK_ALIGN * (index as u64 + 1),
                "each bank starts at a 2 MiB base, so it maps with large leaves"
            );
            match load.source {
                LoadSource::Disk { device, range } => {
                    assert_eq!(device, 0);
                    assert_eq!(range, part, "the read is the header's own extent");
                }
                _ => panic!("a native extent is read from the Image's disk"),
            }
            assert_eq!(loads.covers(index as u32).unwrap(), part);
        }
        // The plan's classes are the payload in order and do not overlap.
        let ends: std::vec::Vec<u64> = parts.iter().map(|p| p.offset + p.bytes).collect();
        assert!(ends.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(*ends.last().unwrap(), parts[2].offset + parts[2].bytes);
    }
}

/// The one plan either Image format produces.
///
/// A graph Image's directory and a native Image's header name their payload
/// differently, but both end as `<bank, destination, source>` loads: the
/// loader below reads this, not the format.
pub enum Loads<'a, 'image> {
    Graph(ImageLoads<'a, 'image>),
    Native(NativeLoads<'a>),
}
impl<'a, 'image> Loads<'a, 'image> {
    pub fn graph(
        source: ModelSource,
        directory: &'a Directory<'image>,
        metadata_capacity: u64,
        source_capacity: u64,
    ) -> ImageResult<Self> {
        ImageLoads::new(source, directory, metadata_capacity, source_capacity).map(Self::Graph)
    }
    pub fn native(header: NativeHeader, source: FileRange, disk_bytes: u64) -> ImageResult<Self> {
        NativeLoads::new(header, source, disk_bytes).map(Self::Native)
    }
    pub fn count(&self) -> u32 {
        match self {
            Self::Graph(graph) => graph.load_count(),
            Self::Native(native) => native.load_count(),
        }
    }
    pub fn load(&self, index: u32) -> ImageResult<ImageLoad> {
        match self {
            Self::Graph(graph) => graph.load(index),
            Self::Native(native) => native.load(index),
        }
    }
    /// The header extent load `index` covers, for a native plan.
    pub fn covers(&self, index: u32) -> ImageResult<FileRange> {
        match self {
            Self::Native(native) => native.covers(index),
            Self::Graph(_) => Err(ImageError::Invalid),
        }
    }
    /// The loads that read the weight source rather than the metadata disk.
    pub fn weight_loads(&self) -> u32 {
        (0..self.count())
            .filter(|&i| {
                matches!(
                    self.load(i),
                    Ok(ImageLoad {
                        source: LoadSource::LogicalDisk { .. },
                        ..
                    })
                )
            })
            .count() as u32
    }
}
