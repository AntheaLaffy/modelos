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
use crate::{gpu::program::StagingLayout, resources::ObjectId, Error, Result};
use core::mem::{size_of, size_of_val};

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

/// Bounded graph-data writer, shared by architecture catalogues. This only
/// serializes the format above; `compose` remains the sole graph walker.
pub struct Writer<const F: usize, const B: usize, const S: usize, const N: usize> {
    facts: [u32; F],
    buffers: [BufferSpec; B],
    buffer_count: usize,
    stages: [StageSpec; S],
    stage_count: usize,
    names: [u8; N],
    name_bytes: usize,
    shapes: [u32; 128],
    shape_words: usize,
}

impl<const F: usize, const B: usize, const S: usize, const N: usize> Writer<F, B, S, N> {
    pub fn new(facts: [u32; F]) -> Self {
        Self {
            facts,
            buffers: [BufferSpec::default(); B],
            buffer_count: 0,
            stages: [StageSpec::default(); S],
            stage_count: 0,
            names: [0; N],
            name_bytes: 0,
            shapes: [0; 128],
            shape_words: 0,
        }
    }
    fn name(&mut self, name: &str) -> Result<u32> {
        let name = name.as_bytes();
        let at = self.name_bytes;
        let end = at + name.len() + 1;
        let output = self.names.get_mut(at..end).ok_or(Error::Capacity)?;
        output[..name.len()].copy_from_slice(name);
        output[name.len()] = 0;
        self.name_bytes = end;
        Ok(at as u32)
    }
    pub fn buffer(&mut self, _index: u32, name: &str, element: u32, dims: [Term; 3]) -> Result<()> {
        if self.buffer_count == self.buffers.len() {
            return Err(Error::Capacity);
        }
        let name = self.name(name)?;
        self.buffers[self.buffer_count] = BufferSpec {
            name,
            element,
            dims,
        };
        self.buffer_count += 1;
        Ok(())
    }
    /// The buffers `(index, name, element, dims)` in order.
    pub fn buffers(&mut self, rows: &[(u32, &str, u32, [Term; 3])]) -> Result<()> {
        rows.iter()
            .try_for_each(|&(i, name, element, dims)| self.buffer(i, name, element, dims))
    }
    /// The stages `(op, operands)` that run once, at `layer`, in `segment`.
    pub fn ops(&mut self, layer: u32, segment: u32, rows: &[(&str, &[Operand])]) -> Result<()> {
        rows.iter()
            .try_for_each(|&(op, operands)| self.once(op, layer, segment, operands))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn stage(
        &mut self,
        op: &str,
        first: u32,
        last: u32,
        every: u32,
        residues: u32,
        segment: u32,
        operands: &[Operand],
    ) -> Result<()> {
        let mut stage = StageSpec {
            first,
            last,
            every,
            residues,
            segment,
            count: operands.len() as u32,
            ..StageSpec::default()
        };
        stage.operands[..operands.len()].copy_from_slice(operands);
        self.push_stage(op, stage)
    }

    /// A stage that runs once, at `layer`.
    pub fn once(&mut self, op: &str, layer: u32, segment: u32, operands: &[Operand]) -> Result<()> {
        self.stage(op, layer, layer, 0, 0, segment, operands)
    }

    /// A stage that runs at every layer up to `last`.
    pub fn each(&mut self, op: &str, last: u32, segment: u32, operands: &[Operand]) -> Result<()> {
        self.stage(op, 0, last, 1, 1, segment, operands)
    }

    fn push_stage(&mut self, op: &str, mut stage: StageSpec) -> Result<()> {
        if self.stage_count == self.stages.len() {
            return Err(Error::Capacity);
        }
        stage.op = self.name(op)?;
        self.stages[self.stage_count] = stage;
        self.stage_count += 1;
        Ok(())
    }
    /// Append declarative graph data, binding its ports to this graph's
    /// operands. Unbound buffers get fresh arena slots; local facts become
    /// constants. On success `buffers` contains the fragment's operand map.
    /// A refused append leaves the graph unchanged.
    /// This serializes one graph; `compose` remains its only execution walk.
    pub fn append(
        &mut self,
        graph: &Graph<'_>,
        bindings: &[(Operand, Operand)],
        buffers: &mut [Operand],
    ) -> Result<()> {
        let buffers = buffers.get_mut(..graph.buffers.len()).ok_or(Error::Capacity)?;
        let before = (self.buffer_count, self.stage_count, self.name_bytes);
        let result = (|| {
            let binding = |source: Operand| {
                bindings
                    .iter()
                    .find(|(from, _)| *from == source)
                    .map(|(_, to)| *to)
            };
            for (index, buffer) in buffers.iter_mut().enumerate() {
                let source = Operand { kind: Operand::BUFFER, index: index as u32 };
                *buffer = if let Some(destination) = binding(source) {
                    destination
                } else {
                    let mut spec: BufferSpec = read(&graph.buffers[index]);
                    for term in &mut spec.dims {
                        if term.kind == Term::FACT {
                            *term = Term::constant(graph.fact_value(term.value));
                        }
                    }
                    let index = self.buffer_count as u32;
                    self.buffer(index, graph.name(spec.name)?, spec.element, spec.dims)?;
                    Operand { index, ..source }
                };
            }
            for mut stage in graph.stage_records() {
                for operand in &mut stage.operands[..stage.count as usize] {
                    *operand = if operand.kind == Operand::BUFFER {
                        buffers[operand.index as usize]
                    } else if let Some(destination) = binding(*operand) {
                        destination
                    } else if operand.kind == Operand::FACT {
                        Operand {
                            kind: Operand::CONSTANT,
                            index: graph.fact_value(operand.index),
                        }
                    } else {
                        *operand
                    };
                }
                stage.operands[stage.count as usize..].fill(Operand::default());
                self.push_stage(graph.name(stage.op)?, stage)?;
            }
            Ok(())
        })();
        if result.is_err() {
            (self.buffer_count, self.stage_count, self.name_bytes) = before;
        }
        result
    }
    /// Image-declared physical passes and command capacity at a zero-byte
    /// constant bank. The loader adds Code's actual bank stride, not launches.
    pub fn shape(
        &mut self, id: ShapeClassId, slots: u32, candidates: u32,
        staging: StagingLayout, passes: &[PassShape],
    ) -> Result<()> {
        let words = self.shapes
            .get_mut(self.shape_words..self.shape_words + 7 + passes.len() * 3)
            .ok_or(Error::Capacity)?;
        words[..7].copy_from_slice(&[
            id.0, slots, candidates, staging.descriptors as u32, staging.push_words as u32,
            staging.kernels as u32, passes.len() as u32,
        ]);
        for (out, pass) in words[7..].chunks_exact_mut(3).zip(passes) {
            out.copy_from_slice(&[u32::from(pass.id), pass.rows, pass.segments]);
        }
        self.shape_words += words.len();
        Ok(())
    }
    /// Serialize the graph once the destination can hold all of its records.
    pub fn finish(&self, out: &mut [u8]) -> Result<usize> {
        let names = self.name_bytes.next_multiple_of(4);
        let slots = self.stages[..self.stage_count].iter().map(|s| s.count as usize).max().unwrap_or(0).max(16);
        let stage_bytes = 28 + slots * size_of::<Operand>();
        let header = Header {
            magic: MAGIC,
            version: 1,
            facts: self.facts.len() as u32,
            buffers: self.buffer_count as u32,
            stages: self.stage_count as u32,
            names_bytes: names as u32,
            reserved: (if slots == 16 { 0 } else { slots as u32 }) | ((self.shape_words as u32) << 8),
        };
        let buffers = &self.buffers[..self.buffer_count];
        let stages = &self.stages[..self.stage_count];
        let bytes = size_of::<Header>()
            + size_of_val(&self.facts)
            + size_of_val(buffers)
            + stages.len() * stage_bytes
            + names + self.shape_words * 4;
        let out = out.get_mut(..bytes).ok_or(Error::Capacity)?;
        let mut at = 0;
        let mut put = |bytes: &[u8]| {
            let end = at + bytes.len();
            out[at..end].copy_from_slice(bytes);
            at = end;
        };
        put(record_bytes(core::slice::from_ref(&header)));
        for fact in &self.facts {
            put(&fact.to_le_bytes());
        }
        put(record_bytes(buffers));
        for stage in stages { put(&record_bytes(core::slice::from_ref(stage))[..stage_bytes]); }
        put(&self.names[..self.name_bytes]);
        put(&[0; 3][..names - self.name_bytes]);
        for word in &self.shapes[..self.shape_words] { put(&word.to_le_bytes()); }
        Ok(at)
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

/// Identity of the reusable program before any Instance binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemplateKey {
    /// The Image-owned object in whose lifetime the template is installed.
    pub image: ObjectId,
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
    names: &'a [u8],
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
            names,
            shapes,
        };
        // Check each record's format and its name bytes at the parse boundary.
        for b in buffers.iter().map(read::<BufferSpec, _>) {
            graph.name(b.name)?;
            for t in b.dims {
                match t.kind {
                    Term::CONSTANT | Term::ROWS | Term::FACT => {}
                    Term::BLOCKS if t.value > 0 => {}
                    _ => return Err(Error::Invalid),
                }
            }
        }
        for s in graph.stage_records() {
            graph.name(s.op)?;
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
    pub fn fact(&self, index: u32) -> Result<u32> {
        self.facts
            .get(index as usize)
            .map(|&bytes| u32::from_le_bytes(bytes))
            .ok_or(Error::Invalid)
    }
    pub fn buffers(&self) -> u32 {
        self.buffers.len() as u32
    }
    pub fn buffer(&self, index: u32) -> Result<BufferSpec> {
        self.buffers.get(index as usize).map(read).ok_or(Error::Invalid)
    }
    pub fn stages(&self) -> u32 {
        (self.stages.len() / self.stage_bytes) as u32
    }
    pub fn stage(&self, index: u32) -> Result<StageSpec> {
        self.stage_records().nth(index as usize).ok_or(Error::Invalid)
    }

    pub(super) fn stage_records(&self) -> impl Iterator<Item = StageSpec> + '_ {
        self.stages.chunks_exact(self.stage_bytes).map(|bytes| {
            let mut stage = StageSpec::default();
            // The parser bounded this integer record by StageSpec's capacity.
            unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), (&mut stage as *mut StageSpec).cast::<u8>(), bytes.len()); }
            stage
        })
    }

    /// The graph reader already admitted the index in this operand or term.
    pub(super) fn fact_value(&self, index: u32) -> u32 {
        u32::from_le_bytes(self.facts[index as usize])
    }
    /// The NUL-terminated name at `offset` in the names.
    pub fn name(&self, offset: u32) -> Result<&'a str> {
        let tail = self.names.get(offset as usize..).ok_or(Error::Invalid)?;
        let n = tail.iter().position(|&b| b == 0).ok_or(Error::Invalid)?;
        core::str::from_utf8(&tail[..n]).map_err(|_| Error::Invalid)
    }
    /// A buffer's bytes for a round of `rows`.
    pub fn buffer_bytes(&self, index: u32, rows: u32) -> Result<u64> {
        self.size_buffer(self.buffer(index)?, rows)
    }

    fn size_buffer(&self, b: BufferSpec, rows: u32) -> Result<u64> {
        let mut bytes = u64::from(b.element);
        for t in b.dims {
            let factor = match t.kind {
                Term::CONSTANT => t.value,
                Term::ROWS => rows,
                Term::BLOCKS => rows.div_ceil(t.value),
                _ => self.fact_value(t.value),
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
        self.visit_layout(rows, |index, span| offsets[index] = span.start)
    }

    /// Visit each buffer's byte interval in layout order. The composer uses
    /// these same sizes when it resolves operands across repeated stages.
    pub(super) fn visit_layout(
        &self,
        rows: u32,
        visit: impl FnMut(usize, core::ops::Range<u64>),
    ) -> Result<u64> {
        let mut sizes = [0; MAX_BUFFERS];
        for (size, buffer) in sizes.iter_mut().zip(self.buffers.iter().map(read)) {
            *size = self.size_buffer(buffer, rows)?;
        }
        place(&sizes[..self.buffers.len()], visit)
    }
}

/// The one arena placement: buffers in order, each 256-byte aligned as the
/// kernels' vector loads need. Returns the arena's end.
pub fn place(sizes: &[u64], mut visit: impl FnMut(usize, core::ops::Range<u64>)) -> Result<u64> {
    let mut at = 0u64;
    for (index, &bytes) in sizes.iter().enumerate() {
        let start = at.checked_add(255).ok_or(Error::Capacity)? & !255;
        at = start.checked_add(bytes).ok_or(Error::Capacity)?;
        visit(index, start..at);
    }
    Ok(at)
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
