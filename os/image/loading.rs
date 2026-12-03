// SPDX-License-Identifier: MIT
//! Image source and staging descriptors for the existing activation owners.
//! These pure views allocate, read, map, submit and publish nothing.
use super::{
    BootSegment, Directory, FileRange, Initialization, ModelSource,
    NativePart, Part, Sources, Tensors,
};
use super::{Error as ImageError, Result as ImageResult};
use crate::gpu::page_tables::Mapping;

/// Split admitted opaque weights by the hardware leaf span; parsed parts stay whole.
pub fn staging_ranges(kind: NativePart, mut whole: FileRange) -> impl Iterator<Item = FileRange> {
    let chunk = if kind == NativePart::Weights {
        crate::gpu::page_tables::BACKING_SPAN
    } else {
        whole.bytes
    };
    core::iter::from_fn(move || {
        if whole.bytes == 0 { return None; }
        let range = FileRange { offset: whole.offset, bytes: whole.bytes.min(chunk) };
        whole.offset += range.bytes;
        whole.bytes -= range.bytes;
        Some(range)
    })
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
/// A tensor or control bank has a RAM Object of its own and starts `BANK_ALIGN`
/// into it, so it maps at its alias VA with 2 MiB leaves and a sector-rounded
/// read has room before its first span. Program banks sit one after another in
/// the program arena, each at the next `BANK_ALIGN` boundary.
pub const BANK_ALIGN: u64 = 2 << 20;
/// Bytes kept free after each bank. A disk read covers whole sectors, so up
/// to 511 bytes past a span's end, and up to 504 before the next span's start,
/// receive the source's neighbouring bytes.
pub const BANK_GAP: u64 = 1024;
/// The banks whose Image keeps a RAM staging mapping (tier 1 with an alias
/// and `keep_staging`), in directory order,
/// tensors then controls, as `(control, bank)`.
pub fn staged_banks<'a>(directory: &'a Directory<'_>) -> impl Iterator<Item = (bool, u32)> + 'a {
    [(false, &directory.tensors), (true, directory.controls())]
        .into_iter()
        .flat_map(|(control, tensors)| {
            (0..tensors.banks())
                .filter(move |&b| tensors.bank(b).is_ok_and(|bank| bank.tier == 1 && bank.aliases != 0 && bank.keep_staging != 0))
                .map(move |b| (control, b))
        })
}
/// A staged bank's whole-Object mapping: the residency lists them last, in
/// `staged_banks` order.
pub fn staging<'m>(
    directory: &Directory<'_>,
    mappings: &[&'m Mapping],
    control: bool,
    bank: u32,
) -> Option<&'m Mapping> {
    let at = staged_banks(directory).position(|staged| staged == (control, bank))?;
    let first = mappings.len().checked_sub(staged_banks(directory).count())?;
    mappings.get(first + at).copied()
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
        if pe > metadata_capacity || ie > metadata_capacity {
            return Err(ImageError::Invalid);
        }
        let mut this = Self {
            directory,
            programs,
            initializer,
            source_device, loads: 0,
            sources,
        };
        this.loads = directory.program_banks().checked_add(u32::try_from(this.data_loads().count()).map_err(|_| ImageError::Invalid)?).ok_or(ImageError::Invalid)?;
        Ok(this)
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
    fn data_loads(&self) -> impl Iterator<Item = ImageResult<ImageLoad>> + '_ + use<'_, 'a, 'image> {
        [(false, self.directory.tensors), (true, *self.directory.controls())].into_iter()
            .flat_map(move |(control, tensors)| Self::tensor_loads(tensors, control, self.initializer, self.source_device))
    }
    fn tensor_loads(tensors: Tensors<'image>, control: bool, initializer: BootSegment, source_device: u32)
        -> impl Iterator<Item = ImageResult<ImageLoad>> + 'image {
                (0..tensors.banks()).flat_map(move |bank| {
                    let b = tensors.bank(bank).unwrap();
                    (b.first..b.first + b.count).flat_map(move |index| {
                        let span = tensors.initialization(index);
                        let chunk = if b.keep_staging == 0 {
                            crate::gpu::page_tables::BACKING_SPAN
                        } else { u64::MAX };
                        let count = span.as_ref().map_or(1, |s| s.bytes.div_ceil(chunk));
                        (0..count).map(move |piece| {
                            let span = span.as_ref().map_err(|e| *e)?;
                            let offset = piece * chunk;
                            let bytes = (span.bytes - offset).min(chunk);
                            let source = match span.source {
                                Initialization::Zero => LoadSource::Zero,
                                Initialization::Payload(at) => Self::read(initializer, at.checked_add(offset).ok_or(ImageError::Invalid)?, bytes)?,
                                Initialization::Source(at) => LoadSource::LogicalDisk {
                                    device: source_device,
                                    range: FileRange { offset: at.checked_add(offset).ok_or(ImageError::Invalid)?, bytes },
                                },
                            };
                            Ok(ImageLoad {
                                bank: if control { LoadBank::Control(bank) } else { LoadBank::Tensor(bank) },
                                destination_offset: BANK_ALIGN.checked_add(span.offset).and_then(|at| at.checked_add(offset)).ok_or(ImageError::Invalid)?,
                                bytes, source,
                            })
                        })
                    })
                })
    }
    /// Each bank reservation/alias comes from directory(), and each load is
    /// an existing disk/zero/DMA Op at that bank's owner-reserved offset. Gaps
    /// stay uninitialized, not implicitly zero or safe to read. The enclosing
    /// activation owns all reservations and waits for every real final fence.
    pub fn iter(&self) -> impl Iterator<Item = ImageResult<ImageLoad>> + '_ {
        let mut base = Ok(BANK_ALIGN);
        (0..self.directory.program_banks()).map(move |index| {
            let bank = self.directory.bank(index)?;
            let destination_offset = base?;
            base = destination_offset.checked_add(bank.bytes)
                .and_then(|n| n.checked_add(BANK_GAP + BANK_ALIGN - 1))
                .map(|n| n & !(BANK_ALIGN - 1)).ok_or(ImageError::Invalid);
            Ok(ImageLoad {
                bank: LoadBank::Program(index),
                destination_offset,
                bytes: bank.bytes,
                source: Self::read(self.programs, bank.source, bank.bytes)?,
            })
        }).chain(self.data_loads())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn range(offset: u64, bytes: u64) -> FileRange {
        FileRange { offset, bytes }
    }

    #[test]
    fn staging_keeps_parsed_parts_whole_and_splits_weights_by_leaf_span() {
        let span = crate::gpu::page_tables::BACKING_SPAN;
        let whole = range(4096, span * 2 + 100);
        assert_eq!(staging_ranges(NativePart::Rotary, whole).collect::<Vec<_>>(), [whole]);
        assert_eq!(staging_ranges(NativePart::Weights, whole).collect::<Vec<_>>(), [
            range(4096, span), range(4096 + span, span), range(4096 + 2 * span, 100),
        ]);
    }

    #[test]
    fn a_piece_is_placed_by_its_offset_inside_the_whole() {
        let span = crate::gpu::page_tables::BACKING_SPAN;
        let whole = range(1000, span * 2 + 300);
        for (index, piece) in staging_ranges(NativePart::Weights, whole).enumerate() {
            assert_eq!(piece.offset - whole.offset, index as u64 * span);
        }
    }

    #[test]
    fn streaming_splits_io_without_splitting_a_banks_logical_extent() {
        let chunk = crate::gpu::page_tables::BACKING_SPAN;
        let bytes = chunk * 2 + 91;
        let segment = BootSegment { kind: 0, device: 17, physical: 0,
            bytes: bytes + 4096, sector: 7, crc: 0, source_device: 0 };
        for keep in [0u32, 1] {
            for kind in [0u32, 1, 2] {
                let mut raw = Vec::new();
                for n in [0u64, bytes, bytes] { raw.extend_from_slice(&n.to_le_bytes()); }
                for n in [1u32, 1, 1, 0, 0, 0] { raw.extend_from_slice(&n.to_le_bytes()); }
                raw.extend_from_slice(&(bytes + 17).to_le_bytes());
                for n in [0u32, 1, 0, 1, 1, keep] { raw.extend_from_slice(&n.to_le_bytes()); }
                for n in [17u64, bytes, 1001] { raw.extend_from_slice(&n.to_le_bytes()); }
                for n in [kind, 0, 0, 0] { raw.extend_from_slice(&n.to_le_bytes()); }
                raw.extend_from_slice(&0u64.to_le_bytes());
                let tensors = Tensors::parse(&raw, 0).unwrap();
                let loads: Vec<_> = ImageLoads::tensor_loads(tensors, false, segment, 11)
                    .collect::<ImageResult<_>>().unwrap();
                assert_eq!(loads.len(), if keep == 0 { 3 } else { 1 });
                let mut at = 0;
                for load in loads {
                    assert_eq!(load.bank, LoadBank::Tensor(0));
                    assert_eq!(load.destination_offset, BANK_ALIGN + 17 + at);
                    let expected = if keep == 0 { (bytes - at).min(chunk) } else { bytes };
                    assert_eq!(load.bytes, expected);
                    assert_eq!(load.source, match kind {
                        0 => LoadSource::Zero,
                        1 => LoadSource::Disk { device: 17, range: range(7 * 512 + 1001 + at, expected) },
                        _ => LoadSource::LogicalDisk { device: 11, range: range(1001 + at, expected) },
                    });
                    at += load.bytes;
                }
                assert_eq!(at, bytes);
            }
        }
    }

    mod paths {
        extern crate std;
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/support/paths.rs"));
    }

    /// The retained Flash parts file: its header locates the Directory and the
    /// program and initializer segments the plan reads from.
    fn flash_loads(f: impl FnOnce(&Directory<'_>, ModelSource, u64)) {
        extern crate std;
        use std::io::{Read, Seek, SeekFrom};
        let mut file = std::fs::File::open(paths::present(paths::flash_parts())).unwrap();
        let capacity = file.metadata().unwrap().len();
        let mut header = [0u8; 512];
        file.read_exact(&mut header).unwrap();
        let u64at = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
        let (at, bytes) = (u64at(48), u64at(56));
        let mut input = alloc::vec![0u8; bytes as usize];
        file.seek(SeekFrom::Start(at)).unwrap();
        file.read_exact(&mut input).unwrap();
        let directory = Directory::parse(&input).unwrap();
        let segment = |device, bytes, sector| BootSegment {
            kind: 0,
            device,
            physical: 0,
            bytes,
            sector,
            crc: 0,
            source_device: 0,
        };
        let source = ModelSource::Graph {
            programs: segment(17, u64at(40), u64at(32) / 512),
            initializer: segment(17, bytes, at / 512),
            source_device: 11,
        };
        f(&directory, source, capacity);
    }

    #[test]
    fn a_load_plan_covers_every_program_bank_and_tensor_and_control_span_in_that_order() {
        flash_loads(|directory, source, capacity| {
            let loads = ImageLoads::new(source, directory, capacity).unwrap();
            let programs = directory.program_banks();
            let tensors = directory.tensors.spans();
            assert_eq!(
                loads.load_count(),
                programs + tensors + directory.controls().spans()
            );
            assert_eq!(loads.source(), source);
            for (index, load) in loads.iter().enumerate() {
                let index = index as u32;
                let load = load.unwrap();
                assert!(load.bytes > 0);
                assert!(load.destination_offset >= BANK_ALIGN);
                match load.bank {
                    LoadBank::Program(bank) => {
                        assert_eq!((index < programs, bank), (true, index));
                        assert_eq!(load.destination_offset, program_base(directory, bank).unwrap());
                        let LoadSource::Disk { device, range } = load.source else {
                            panic!("a program bank is read from the program segment");
                        };
                        assert_eq!(device, 17);
                        assert_eq!(range.bytes, load.bytes);
                    }
                    LoadBank::Tensor(_) => assert!((programs..programs + tensors).contains(&index)),
                    LoadBank::Control(_) => assert!(index >= programs + tensors),
                }
            }
            assert_eq!(loads.iter().count(), loads.load_count() as usize);
        });
    }

    #[test]
    fn a_load_plan_refuses_a_native_source_and_segments_that_do_not_fit() {
        flash_loads(|directory, source, capacity| {
            let ModelSource::Graph { programs, initializer, source_device } = source else {
                unreachable!()
            };
            let native = ModelSource::Native { image: programs };
            let refused = |source, capacity| {
                ImageLoads::new(source, directory, capacity).err()
            };
            assert_eq!(refused(native, capacity), Some(ImageError::Invalid));
            let end = |s: BootSegment| s.sector * 512 + s.bytes;
            let short = end(programs).max(end(initializer)) - 1;
            assert_eq!(refused(source, short), Some(ImageError::Invalid));
            let far = BootSegment { sector: u64::MAX, ..programs };
            let far = ModelSource::Graph { programs: far, initializer, source_device };
            assert_eq!(refused(far, capacity), Some(ImageError::Invalid));
        });
    }

    #[test]
    fn tensor_and_control_loads_read_payload_from_the_initializer_and_source_from_the_logical_disk() {
        flash_loads(|directory, source, capacity| {
            let loads = ImageLoads::new(source, directory, capacity).unwrap();
            let ModelSource::Graph { initializer, .. } = source else { unreachable!() };
            let start = initializer.sector * 512;
            let (mut disk, mut logical, mut zero) = (0, 0, 0);
            for load in loads.iter().skip(directory.program_banks() as usize) {
                let load = load.unwrap();
                match load.source {
                    LoadSource::Zero => zero += 1,
                    LoadSource::Disk { device, range } => {
                        disk += 1;
                        assert_eq!(device, initializer.device);
                        assert_eq!(range.bytes, load.bytes);
                        assert!(range.offset >= start);
                        assert!(range.offset + range.bytes <= start + initializer.bytes);
                    }
                    LoadSource::LogicalDisk { device, range } => {
                        logical += 1;
                        assert_eq!(device, 11);
                        assert_eq!(range.bytes, load.bytes);
                    }
                }
            }
            assert!(disk + logical + zero > 0);
        });
    }
}
