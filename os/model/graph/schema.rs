// SPDX-License-Identifier: MIT
//! Image architecture graph data and its MOSARC01 encoding.
//!
//! The format, little-endian, every record 4-byte aligned:
//!
//! - `Header`, then `facts` u32 values, then `buffers` `BufferSpec`s, then
//!   `stages` `StageSpec`s, then the names: NUL-terminated UTF-8, which
//!   `BufferSpec::name` and `StageSpec::op` index by byte offset. Header reserved
//!   stores the operand capacity in its low byte (0 means 16), and the
//!   trailing shape appendix length in u32 words in its upper bits. Each
//!   shape names its class, batch slots, candidate count, StagingLayout at
//!   a zero-byte bank and pass count, then (id, rows, segments) u32 records.
use crate::{gpu::program::StagingLayout, Error, Result};
use core::mem::{size_of, size_of_val};
use alloc::vec::Vec;

pub(super) const MAGIC: [u8; 8] = *b"MOSARC01";
/// The most operands one stage names.
pub const OPERANDS: usize = 64;
/// The most buffers a graph declares; a round's arena layout is this many
/// offsets.
pub const MAX_BUFFERS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Header {
    pub magic: [u8; 8],
    pub version: u32,
    pub facts: u32,
    pub buffers: u32,
    pub stages: u32,
    pub names_bytes: u32,
    pub reserved: u32,
}

/// One factor of a buffer's size: a constant, the round's rows, the rows in
/// blocks of `value` rounded up, or one of the graph's facts.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Term {
    pub kind: u32,
    pub value: u32,
}
impl Term {
    pub const CONSTANT: u32 = 0;
    pub const ROWS: u32 = 1;
    pub const FACT: u32 = 2;
    pub const BLOCKS: u32 = 3;
    pub const fn constant(value: u32) -> Self {
        Self {
            kind: Self::CONSTANT,
            value,
        }
    }
    pub const fn rows() -> Self {
        Self {
            kind: Self::ROWS,
            value: 0,
        }
    }
    pub const fn fact(index: u32) -> Self {
        Self {
            kind: Self::FACT,
            value: index,
        }
    }
    pub const fn blocks(of: u32) -> Self {
        Self {
            kind: Self::BLOCKS,
            value: of,
        }
    }
}

/// An intermediate buffer: its name and its size, the product of an
/// element's bytes and three terms.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferSpec {
    pub name: u32,
    pub element: u32,
    pub dims: [Term; 3],
}

/// What an operand names: an arena buffer, a weight tensor role of the
/// stage's layer, a state group of the Request, a Live port role, a fact
/// passed by value, or a constant (its `index` is the value).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Operand {
    pub kind: u32,
    pub index: u32,
}
impl Operand {
    pub const BUFFER: u32 = 0;
    pub const WEIGHT: u32 = 1;
    pub const STATE: u32 = 2;
    pub const LIVE: u32 = 3;
    pub const FACT: u32 = 4;
    pub const CONSTANT: u32 = 5;
    pub const fn weight(index: u32) -> Self {
        Self { kind: Self::WEIGHT, index }
    }
    pub const fn live(index: u32) -> Self {
        Self { kind: Self::LIVE, index }
    }
    pub const fn fact(index: u32) -> Self {
        Self { kind: Self::FACT, index }
    }
}

/// One stage: the vocabulary operation it runs, the layers it applies to
/// (`first..=last`: of every `every` layers counted from `first`, those whose
/// remainder has its bit set in `residues`; `every` 0 runs it once,
/// before the layers, at layer `first`), the segment of a layer it belongs to
/// (a layer may run as several Programs, split where the host must see a
/// result first), and its operands.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageSpec {
    pub op: u32,
    pub first: u32,
    pub last: u32,
    pub every: u32,
    pub residues: u32,
    pub segment: u32,
    pub count: u32,
    pub operands: [Operand; OPERANDS],
}

impl Default for StageSpec {
    fn default() -> Self {
        Self { op: 0, first: 0, last: 0, every: 0, residues: 0, segment: 0,
            count: 0, operands: [Operand::default(); OPERANDS] }
    }
}

/// Graph declarations and the shared MOSARC01 encoder. `compose` remains
/// the sole graph walker; architecture producers supply data only.
pub struct Writer {
    facts: Vec<u32>,
    buffers: Vec<BufferSpec>,
    stages: Vec<StageSpec>,
    names: Vec<u8>,
    shapes: Vec<u32>,
}

impl Writer {
    pub fn new(facts: impl IntoIterator<Item = u32>) -> Self {
        Self { facts: facts.into_iter().collect(), buffers: Vec::new(), stages: Vec::new(),
            names: Vec::new(), shapes: Vec::new() }
    }
    fn name(&mut self, name: &str) -> u32 {
        let at = self.names.len() as u32;
        self.names.extend_from_slice(name.as_bytes());
        self.names.push(0);
        at
    }
    pub fn buffer(&mut self, name: &str, element: u32, dims: [Term; 3]) {
        let name = self.name(name);
        self.buffers.push(BufferSpec { name, element, dims });
    }
    #[allow(clippy::too_many_arguments)]
    pub fn stage(
        &mut self, op: &str, first: u32, last: u32, every: u32,
        residues: u32, segment: u32, operands: &[Operand],
    ) {
        let mut stage = StageSpec { op: self.name(op), first, last, every, residues, segment,
            count: operands.len() as u32, ..StageSpec::default() };
        stage.operands[..operands.len()].copy_from_slice(operands);
        self.stages.push(stage);
    }
    /// A stage that runs once, at `layer`.
    pub fn once(&mut self, op: &str, layer: u32, segment: u32, operands: &[Operand]) {
        self.stage(op, layer, layer, 0, 0, segment, operands);
    }
    /// Image-declared physical passes at a zero-byte constant bank.
    /// The loader adds Code's actual bank stride, not launches.
    pub fn shape(
        &mut self, id: ShapeClassId, slots: u32, candidates: u32,
        staging: StagingLayout, passes: &[PassShape],
    ) {
        self.shapes.extend_from_slice(&[
            id.0, slots, candidates, staging.descriptors as u32, staging.push_words as u32,
            staging.kernels as u32, passes.len() as u32,
        ]);
        for pass in passes {
            self.shapes.extend_from_slice(&[u32::from(pass.id), pass.rows, pass.segments]);
        }
    }
    pub fn finish(&self) -> Vec<u8> {
        let names = self.names.len().next_multiple_of(4);
        let slots = self.stages.iter().map(|s| s.count as usize).max().unwrap_or(0).max(16);
        let header = Header {
            magic: MAGIC, version: 1, facts: self.facts.len() as u32,
            buffers: self.buffers.len() as u32, stages: self.stages.len() as u32,
            names_bytes: names as u32,
            reserved: (if slots == 16 { 0 } else { slots as u32 }) | ((self.shapes.len() as u32) << 8),
        };
        let mut out = record_bytes(core::slice::from_ref(&header)).to_vec();
        for fact in &self.facts { out.extend_from_slice(&fact.to_le_bytes()); }
        out.extend_from_slice(record_bytes(&self.buffers));
        for stage in &self.stages {
            out.extend_from_slice(&record_bytes(core::slice::from_ref(stage))[..28 + slots * size_of::<Operand>()]);
        }
        out.extend_from_slice(&self.names);
        out.resize(out.len() + names - self.names.len(), 0);
        for word in &self.shapes { out.extend_from_slice(&word.to_le_bytes()); }
        out
    }
}

fn record_bytes<T: Copy>(records: &[T]) -> &[u8] {
    // Safety: callers pass initialized, padding-free repr(C) graph records.
    unsafe { core::slice::from_raw_parts(records.as_ptr().cast::<u8>(), size_of_val(records)) }
}

/// Selects a shape declared by this Image's graph producer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeClassId(pub u32);

/// The geometry recorded for one pass. Useful tokens and speculative row
/// allocations belong to the planner and fit within this physical capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassShape {
    pub id: u16,
    pub rows: u32,
    pub segments: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeClass<'a> {
    pub id: ShapeClassId,
    pub batch_slots: u32,
    pub candidates: u32,
    pub staging: StagingLayout,
    passes: &'a [[u8; 12]],
}
impl ShapeClass<'_> {
    pub fn passes(&self) -> impl ExactSizeIterator<Item = PassShape> + Clone + '_ {
        self.passes.iter().map(|record| {
            let [id, rows, segments]: [u32; 3] = read(record);
            PassShape { id: id as u16, rows, segments }
        })
    }
    pub fn staging_layout(&self, bank: usize) -> StagingLayout {
        StagingLayout {
            descriptors: self.staging.descriptors
                + bank.next_multiple_of(256) * self.staging.kernels,
            ..self.staging
        }
    }
}

/// Command shape within one Image-owned cache, before any Instance binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemplateKey {
    pub shape: ShapeClassId,
    /// The segments of the graph the recording visits.
    pub mask: u32,
    /// Producer-declared dimensions of the recorded command shape.
    /// Unused dimensions are zero.
    pub dimensions: [u64; 20],
}

/// A parsed graph, borrowed from the Image's bytes.
#[derive(Clone, Copy)]
pub struct Graph<'a> {
    facts: &'a [[u8; size_of::<u32>()]],
    buffers: &'a [[u8; size_of::<BufferSpec>()]],
    stages: &'a [u8],
    stage_bytes: usize,
    names: &'a str,
    shapes: &'a [u8],
}

fn read<T: Copy, const WIDTH: usize>(record: &[u8; WIDTH]) -> T {
    const { assert!(WIDTH == size_of::<T>()) };
    // All call sites decode repr(C) integer records with no invalid bit patterns.
    unsafe { core::ptr::read_unaligned(record.as_ptr().cast::<T>()) }
}

fn take_records<const WIDTH: usize>(
    data: &[u8],
    count: u32,
) -> Result<(&[[u8; WIDTH]], &[u8])> {
    let size = (count as usize).checked_mul(WIDTH).ok_or(Error::Invalid)?;
    let (bytes, rest) = data.split_at_checked(size).ok_or(Error::Invalid)?;
    Ok((bytes.as_chunks::<WIDTH>().0, rest))
}

impl<'a> Graph<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let (header, body) = data
            .split_first_chunk::<{ size_of::<Header>() }>()
            .ok_or(Error::Invalid)?;
        let header: Header = read(header);
        if header.magic != MAGIC || header.version != 1 || header.buffers as usize > MAX_BUFFERS {
            return Err(Error::Invalid);
        }
        let (facts, rest) = take_records(body, header.facts)?;
        let (buffers, rest) = take_records(rest, header.buffers)?;
        let slots = (header.reserved as usize & 255).max(16);
        if slots > OPERANDS { return Err(Error::Invalid); }
        let stage_bytes = 28 + slots * size_of::<Operand>();
        let (stages, rest) = rest.split_at_checked(header.stages as usize * stage_bytes).ok_or(Error::Invalid)?;
        let (names, rest) = rest.split_at_checked(header.names_bytes as usize).ok_or(Error::Invalid)?;
        let shapes = rest.get(..(header.reserved >> 8) as usize * 4).ok_or(Error::Invalid)?;
        // Each declaration and its pass records are bounded once at entry.
        let mut remaining = shapes;
        while !remaining.is_empty() {
            let (header, rest) = take_records::<28>(remaining, 1)?;
            let words: [u32; 7] = read(&header[0]);
            let (passes, rest) = take_records::<12>(rest, words[6])?;
            if passes.is_empty() || passes.iter().any(|pass| {
                let [id, rows, _]: [u32; 3] = read(pass);
                id > u16::MAX as u32 || rows == 0
            }) { return Err(Error::Invalid); }
            remaining = rest;
        }
        let graph = Self {
            facts,
            buffers,
            stages,
            stage_bytes,
            names: core::str::from_utf8(names).map_err(|_| Error::Invalid)?,
            shapes,
        };
        // Check each record's format and its name bytes at the parse boundary.
        for b in buffers.iter().map(read::<BufferSpec, _>) {
            graph.names.get(b.name as usize..).and_then(|s| s.split_once('\0')).ok_or(Error::Invalid)?;
            for t in b.dims {
                match t.kind {
                    Term::CONSTANT | Term::ROWS | Term::FACT => {}
                    Term::BLOCKS if t.value > 0 => {}
                    _ => return Err(Error::Invalid),
                }
            }
        }
        for s in graph.stage_records() {
            graph.names.get(s.op as usize..).and_then(|s| s.split_once('\0')).ok_or(Error::Invalid)?;
            if s.count as usize > slots {
                return Err(Error::Invalid);
            }
            if s.operands[..s.count as usize].iter().any(|o| match o.kind {
                Operand::BUFFER | Operand::FACT | Operand::WEIGHT
                | Operand::STATE | Operand::LIVE | Operand::CONSTANT => false,
                _ => true,
            }) {
                return Err(Error::Invalid);
            }
        }
        Ok(graph)
    }
    pub fn shape_classes(&self) -> impl Iterator<Item = ShapeClass<'a>> + '_ {
        let mut bytes = self.shapes;
        core::iter::from_fn(move || {
            if bytes.is_empty() { return None; }
            let (header, rest) = bytes.split_first_chunk::<28>().unwrap();
            let [id, batch_slots, candidates, descriptors, push_words, kernels, count]: [u32; 7] = read(header);
            let (passes, rest) = rest.split_at(count as usize * 12);
            let passes = passes.as_chunks::<12>().0;
            bytes = rest;
            Some(ShapeClass {
                id: ShapeClassId(id), batch_slots, candidates, passes,
                staging: StagingLayout {
                    descriptors: descriptors as usize,
                    push_words: push_words as usize,
                    kernels: kernels as usize,
                },
            })
        })
    }
    pub fn program_capacity(&self) -> (usize, usize) {
        self.shape_classes().fold((0, 0), |(demands, passes), shape| {
            let count = shape.passes().len();
            (demands.max(count * shape.candidates as usize), passes.max(count))
        })
    }
    pub fn shape_class(&self, id: ShapeClassId) -> Option<ShapeClass<'a>> {
        self.shape_classes().find(|shape| shape.id == id)
    }
    /// Replace the Image's fact values with the round's own; the graph's
    /// structure stays the Image's.
    pub fn with_facts(mut self, facts: &'a [[u8; size_of::<u32>()]]) -> Self {
        self.facts = facts;
        self
    }

    pub fn facts(&self) -> u32 {
        self.facts.len() as u32
    }
    pub fn fact(&self, index: u32) -> u32 {
        u32::from_le_bytes(self.facts[index as usize])
    }
    pub fn buffers(&self) -> u32 {
        self.buffers.len() as u32
    }
    pub fn buffer(&self, index: u32) -> BufferSpec {
        read(&self.buffers[index as usize])
    }
    pub fn stages(&self) -> u32 {
        (self.stages.len() / self.stage_bytes) as u32
    }
    pub fn stage(&self, index: u32) -> StageSpec {
        let start = index as usize * self.stage_bytes;
        let bytes = &self.stages[start..start + self.stage_bytes];
        let mut stage = StageSpec::default();
        // The parser bounded this integer record by StageSpec's capacity.
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), (&mut stage as *mut StageSpec).cast::<u8>(), bytes.len()); }
        stage
    }

    pub(super) fn stage_records(&self) -> impl Iterator<Item = StageSpec> + '_ {
        (0..self.stages()).map(|index| self.stage(index))
    }
    /// Borrow a name at an offset admitted by the graph parser.
    pub fn name(&self, offset: u32) -> &'a str {
        self.names[offset as usize..].split('\0').next().unwrap()
    }
    /// A buffer's bytes for `rows`, or Invalid when the record is absent.
    pub fn buffer_bytes(&self, index: u32, rows: u32) -> Result<u64> {
        self.size_buffer(self.buffers.get(index as usize).map(read).ok_or(Error::Invalid)?, rows)
    }

    fn size_buffer(&self, b: BufferSpec, rows: u32) -> Result<u64> {
        let mut bytes = u64::from(b.element);
        for t in b.dims {
            let factor = match t.kind {
                Term::CONSTANT => t.value,
                Term::ROWS => rows,
                Term::BLOCKS => rows.div_ceil(t.value),
                _ => self.fact(t.value),
            };
            bytes = bytes
                .checked_mul(u64::from(factor))
                .ok_or(Error::Capacity)?;
        }
        Ok(bytes)
    }
    /// The arena layout for a round of `rows`: each buffer's offset, 256-byte
    /// aligned as the kernels' vector loads need, and the arena's bytes.
    pub fn layout(&self, rows: u32, offsets: &mut [u64; MAX_BUFFERS]) -> Result<u64> {
        let mut at = 0u64;
        for (offset, buffer) in offsets.iter_mut().zip(self.buffers.iter().map(read)) {
            let bytes = self.size_buffer(buffer, rows)?;
            let start = at.checked_add(255).ok_or(Error::Capacity)? & !255;
            at = start.checked_add(bytes).ok_or(Error::Capacity)?;
            *offset = start;
        }
        Ok(at)
    }
}

impl StageSpec {
    /// Whether this stage runs at `layer` (a layer-free stage runs at
    /// `first`, once).
    pub(super) fn applies(&self, layer: u32) -> bool {
        if layer < self.first || layer > self.last {
            return false;
        }
        if self.every == 0 {
            return layer == self.first;
        }
        (self.residues >> ((layer - self.first) % self.every)) & 1 == 1
    }
}
