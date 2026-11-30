// SPDX-License-Identifier: MIT
//! Image architecture graph data and its MOSARC01 encoding.
//!
//! The format, little-endian, every record 4-byte aligned:
//!
//! - `Header`, then `facts` u32 values, then `buffers` `BufferSpec`s, then
//!   `stages` `StageSpec`s, then the names: NUL-terminated UTF-8, which
//!   `BufferSpec::name` and `StageSpec::op` index by byte offset.
use crate::{resources::ObjectId, Error, Result};
use core::mem::{size_of, size_of_val};

pub const MAGIC: [u8; 8] = *b"MOSARC01";
/// The most operands one stage names.
pub const OPERANDS: usize = 16;
/// The most buffers a graph declares; a round's arena layout is this many
/// offsets.
pub const MAX_BUFFERS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Header {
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
}

/// One stage: the vocabulary operation it runs, the layers it applies to
/// (`first..=last`: of every `every` layers counted from `first`, those whose
/// remainder has its bit set in `residues`; `every` 0 runs it once,
/// before the layers, at layer `first`), the segment of a layer it belongs to
/// (a layer may run as several Programs, split where the host must see a
/// result first), and its operands.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
        }
    }
    fn name(&mut self, name: &str) -> Result<u32> {
        let name = name.as_bytes();
        // An interior terminator would change the operand or operation name
        // the graph reader sees.
        if name.contains(&0) {
            return Err(Error::Invalid);
        }
        let at = self.name_bytes;
        let end = at + name.len() + 1;
        if end > self.names.len() {
            return Err(Error::Capacity);
        }
        self.names[at..end - 1].copy_from_slice(name);
        self.names[end - 1] = 0;
        self.name_bytes = end;
        Ok(at as u32)
    }
    pub fn buffer(&mut self, index: u32, name: &str, element: u32, dims: [Term; 3]) -> Result<()> {
        if index as usize != self.buffer_count || self.buffer_count == self.buffers.len() {
            return Err(Error::Invalid);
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
        if operands.len() > OPERANDS || self.stage_count == self.stages.len() {
            return Err(Error::Capacity);
        }
        let op = self.name(op)?;
        let mut list = [Operand::default(); OPERANDS];
        list[..operands.len()].copy_from_slice(operands);
        self.stages[self.stage_count] = StageSpec {
            op,
            first,
            last,
            every,
            residues,
            segment,
            count: operands.len() as u32,
            operands: list,
        };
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
        if buffers.len() < graph.buffers() as usize {
            return Err(Error::Capacity);
        }
        let before = (self.buffer_count, self.stage_count, self.name_bytes);
        let result = (|| {
            let binding = |source: Operand| {
                bindings
                    .iter()
                    .find(|(from, _)| *from == source)
                    .map(|(_, to)| *to)
            };
            for i in 0..graph.buffers() {
                let source = Operand {
                    kind: Operand::BUFFER,
                    index: i,
                };
                buffers[i as usize] = if let Some(destination) = binding(source) {
                    destination
                } else {
                    let mut spec = graph.buffer(i)?;
                    for term in &mut spec.dims {
                        if term.kind == Term::FACT {
                            *term = Term::constant(graph.fact(term.value)?);
                        }
                    }
                    let index = self.buffer_count as u32;
                    self.buffer(index, graph.name(spec.name)?, spec.element, spec.dims)?;
                    Operand {
                        kind: Operand::BUFFER,
                        index,
                    }
                };
            }
            for i in 0..graph.stages() {
                let mut stage = graph.stage(i)?;
                for operand in &mut stage.operands[..stage.count as usize] {
                    *operand = if let Some(destination) = binding(*operand) {
                        destination
                    } else {
                        match operand.kind {
                            Operand::BUFFER => buffers[operand.index as usize],
                            Operand::FACT => Operand {
                                kind: Operand::CONSTANT,
                                index: graph.fact(operand.index)?,
                            },
                            _ => *operand,
                        }
                    };
                }
                self.stage(
                    graph.name(stage.op)?,
                    stage.first,
                    stage.last,
                    stage.every,
                    stage.residues,
                    stage.segment,
                    &stage.operands[..stage.count as usize],
                )?;
            }
            Ok(())
        })();
        if result.is_err() {
            (self.buffer_count, self.stage_count, self.name_bytes) = before;
        }
        result
    }
    /// Serialize the graph once the destination can hold all of its records.
    pub fn finish(&self, out: &mut [u8]) -> Result<usize> {
        let names = self.name_bytes.next_multiple_of(4);
        let header = Header {
            magic: MAGIC,
            version: 1,
            facts: self.facts.len() as u32,
            buffers: self.buffer_count as u32,
            stages: self.stage_count as u32,
            names_bytes: names as u32,
            reserved: 0,
        };
        let buffers = &self.buffers[..self.buffer_count];
        let stages = &self.stages[..self.stage_count];
        let bytes = size_of::<Header>()
            + size_of_val(&self.facts)
            + size_of_val(buffers)
            + size_of_val(stages)
            + names;
        let out = out.get_mut(..bytes).ok_or(Error::Capacity)?;
        let mut at = 0;
        let mut put = |bytes: &[u8]| {
            let end = at + bytes.len();
            out[at..end].copy_from_slice(bytes);
            at = end;
        };
        put(bytes_of(&header));
        for fact in &self.facts {
            put(&fact.to_le_bytes());
        }
        for buffer in buffers {
            put(bytes_of(buffer));
        }
        for stage in stages {
            put(bytes_of(stage));
        }
        put(&self.names[..self.name_bytes]);
        put(&[0; 3][..names - self.name_bytes]);
        Ok(at)
    }
}

fn bytes_of<T: Copy>(v: &T) -> &[u8] {
    // Safety: a plain `repr(C)` record of integers viewed as its own bytes.
    unsafe { core::slice::from_raw_parts((v as *const T).cast::<u8>(), core::mem::size_of::<T>()) }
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
    pub passes: &'a [PassShape],
}

/// Identity of the reusable program before any Instance binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemplateKey {
    /// The Image-owned object in whose lifetime the template is installed.
    pub image: ObjectId,
    /// Producer's graph revision, independent of the MOSARC01 wire version.
    pub graph_version: u64,
    pub shape: ShapeClassId,
    pub vocabulary_abi: u32,
}

/// A parsed graph, borrowed from the Image's bytes.
#[derive(Clone, Copy)]
pub struct Graph<'a> {
    header: Header,
    data: &'a [u8],
    facts_at: usize,
    buffers_at: usize,
    stages_at: usize,
    names_at: usize,
    shapes: &'a [ShapeClass<'a>],
    template_revision: Option<(u64, u32)>,
}

fn read<T: Copy>(data: &[u8], at: usize) -> Result<T> {
    let end = at.checked_add(size_of::<T>()).ok_or(Error::Invalid)?;
    let bytes = data.get(at..end).ok_or(Error::Invalid)?;
    // Safety: the slice holds size_of::<T>() bytes, and T is a plain
    // `repr(C)` record of integers, valid for any bit pattern.
    Ok(unsafe { core::ptr::read_unaligned(bytes.as_ptr().cast::<T>()) })
}

impl<'a> Graph<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let header: Header = read(data, 0)?;
        if header.magic != MAGIC || header.version != 1 || header.buffers as usize > MAX_BUFFERS {
            return Err(Error::Invalid);
        }
        let facts_at = size_of::<Header>();
        let buffers_at = facts_at + header.facts as usize * 4;
        let stages_at = buffers_at + header.buffers as usize * size_of::<BufferSpec>();
        let names_at = stages_at + header.stages as usize * size_of::<StageSpec>();
        let end = names_at
            .checked_add(header.names_bytes as usize)
            .ok_or(Error::Invalid)?;
        if end > data.len() {
            return Err(Error::Invalid);
        }
        let graph = Self {
            header,
            data,
            facts_at,
            buffers_at,
            stages_at,
            names_at,
            shapes: &[],
            template_revision: None,
        };
        // Every name, term and operand is checked once here, so a walk over
        // the graph meets no malformed record.
        for i in 0..header.buffers {
            let b = graph.buffer(i)?;
            graph.name(b.name)?;
            for t in b.dims {
                match t.kind {
                    Term::CONSTANT | Term::ROWS => {}
                    Term::FACT if t.value < header.facts => {}
                    Term::BLOCKS if t.value > 0 => {}
                    _ => return Err(Error::Invalid),
                }
            }
        }
        for i in 0..header.stages {
            let s = graph.stage(i)?;
            graph.name(s.op)?;
            if s.count as usize > OPERANDS
                || s.first > s.last
                || s.every > 32
                || s.segment > 31
                || (s.every > 0 && s.residues == 0)
            {
                return Err(Error::Invalid);
            }
            for o in &s.operands[..s.count as usize] {
                let valid = match o.kind {
                    Operand::BUFFER => o.index < header.buffers,
                    Operand::FACT => o.index < header.facts,
                    Operand::WEIGHT | Operand::STATE | Operand::LIVE | Operand::CONSTANT => true,
                    _ => false,
                };
                if !valid {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(graph)
    }
    /// Bind the producer's shape declarations at Image setup. Legacy graph
    /// bytes always parse without declarations and still support composition.
    pub fn with_shape_classes(mut self, shapes: &'a [ShapeClass<'a>]) -> Result<Self> {
        for (index, shape) in shapes.iter().enumerate() {
            if shape.passes.is_empty() || shapes[..index].iter().any(|prior| prior.id == shape.id) {
                return Err(Error::Invalid);
            }
            for (index, pass) in shape.passes.iter().enumerate() {
                if pass.rows == 0
                    || pass.segments == 0
                    || shape.passes[..index]
                        .iter()
                        .any(|prior| prior.id == pass.id)
                {
                    return Err(Error::Invalid);
                }
            }
        }
        self.shapes = shapes;
        Ok(self)
    }

    /// Attach the producer's revision of this graph and its registered
    /// vocabulary. They identify the lowered program contract independently
    /// of the wire version used to parse the graph bytes.
    pub fn with_template_revision(
        mut self,
        graph_version: u64,
        vocabulary_abi: u32,
    ) -> Result<Self> {
        if graph_version == 0 || vocabulary_abi == 0 {
            return Err(Error::Invalid);
        }
        self.template_revision = Some((graph_version, vocabulary_abi));
        Ok(self)
    }

    /// Key a supported shape with the Image owner's actual ObjectId.
    /// A legacy graph or an undeclared shape has no template key.
    pub fn template_key(&self, image: ObjectId, shape: ShapeClassId) -> Option<TemplateKey> {
        let (graph_version, vocabulary_abi) = self.template_revision?;
        self.shape_class(shape).ok()?;
        Some(TemplateKey {
            image,
            graph_version,
            shape,
            vocabulary_abi,
        })
    }

    pub fn shape_class(&self, id: ShapeClassId) -> Result<ShapeClass<'a>> {
        self.shapes
            .iter()
            .copied()
            .find(|shape| shape.id == id)
            .ok_or(Error::Invalid)
    }

    pub fn facts(&self) -> u32 {
        self.header.facts
    }
    pub fn fact(&self, index: u32) -> Result<u32> {
        if index >= self.header.facts {
            return Err(Error::Invalid);
        }
        read(self.data, self.facts_at + index as usize * 4)
    }
    pub fn buffers(&self) -> u32 {
        self.header.buffers
    }
    pub fn buffer(&self, index: u32) -> Result<BufferSpec> {
        if index >= self.header.buffers {
            return Err(Error::Invalid);
        }
        read(
            self.data,
            self.buffers_at + index as usize * size_of::<BufferSpec>(),
        )
    }
    pub fn stages(&self) -> u32 {
        self.header.stages
    }
    pub fn stage(&self, index: u32) -> Result<StageSpec> {
        if index >= self.header.stages {
            return Err(Error::Invalid);
        }
        read(
            self.data,
            self.stages_at + index as usize * size_of::<StageSpec>(),
        )
    }
    /// The NUL-terminated name at `offset` in the names.
    pub fn name(&self, offset: u32) -> Result<&'a str> {
        let names = &self.data[self.names_at..self.names_at + self.header.names_bytes as usize];
        let tail = names.get(offset as usize..).ok_or(Error::Invalid)?;
        let n = tail.iter().position(|&b| b == 0).ok_or(Error::Invalid)?;
        core::str::from_utf8(&tail[..n]).map_err(|_| Error::Invalid)
    }
    /// A buffer's bytes for a round of `rows`.
    pub fn buffer_bytes(&self, index: u32, rows: u32) -> Result<u64> {
        let b = self.buffer(index)?;
        let mut bytes = u64::from(b.element);
        for t in b.dims {
            let factor = match t.kind {
                Term::CONSTANT => t.value,
                Term::ROWS => rows,
                Term::BLOCKS => rows.div_ceil(t.value),
                _ => self.fact(t.value)?,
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
        self.visit_layout(rows, |index, offset, _| offsets[index] = offset)
    }

    /// Return one buffer's offset and byte length in this round's arena.
    pub fn buffer_span(&self, index: u32, rows: u32) -> Result<(u64, u64)> {
        if index >= self.buffers() {
            return Err(Error::Invalid);
        }
        let mut span = (0, 0);
        self.visit_layout(rows, |i, offset, bytes| {
            if i == index as usize {
                span = (offset, bytes);
            }
        })?;
        Ok(span)
    }

    /// Visit each buffer's byte interval in layout order. The composer uses
    /// these same sizes when it resolves operands across repeated stages.
    pub(super) fn visit_layout(
        &self,
        rows: u32,
        mut visit: impl FnMut(usize, u64, u64),
    ) -> Result<u64> {
        let mut at = 0u64;
        for i in 0..self.header.buffers {
            let start = at.checked_add(255).ok_or(Error::Capacity)? & !255;
            let bytes = self.buffer_bytes(i, rows)?;
            at = start.checked_add(bytes).ok_or(Error::Capacity)?;
            visit(i as usize, start, bytes);
        }
        Ok(at)
    }
}

impl StageSpec {
    /// Whether this stage runs at `layer` (a layer-free stage runs at
    /// `first`, once).
    pub fn applies(&self, layer: u32) -> bool {
        if layer < self.first || layer > self.last {
            return false;
        }
        if self.every == 0 {
            return layer == self.first;
        }
        (self.residues >> ((layer - self.first) % self.every)) & 1 == 1
    }
}
