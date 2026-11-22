// SPDX-License-Identifier: MIT
//! Flash's rounds as architecture graphs (`modelos_core::model::graph`),
//! built from the Image's geometry: the data the OS's one composer walks
//! (design.md §5 "Per-model code", quotes 171 and 399).
//!
//! So far the graph holds the attention halves of the GDN layers: the
//! hyper-connection read, the GDN recurrence, and the write fused with the
//! feed-forward half's norm (`docs/todo.md` item 4). The QSA layers, the
//! feed-forward halves and the embedding join it as their operations are
//! registered in `flash::vocabulary`.
use super::weights::Geometry;
use modelos_core::model::graph::{BufferSpec, Header, Operand, StageSpec, Term, MAGIC, OPERANDS};
use modelos_core::{Error, Result};

/// Bytes a Flash graph takes, with room to grow.
pub const GRAPH_BYTES: usize = 16 << 10;

/// The graph's facts, in order.
pub mod fact {
    pub const LAYERS: u32 = 0;
    pub const HIDDEN: u32 = 1;
    pub const STREAMS: u32 = 2;
    pub const LOW_RANK: u32 = 3;
    /// Hidden width times the hyper-connection streams.
    pub const WIDE: u32 = 4;
    pub const VALUE: u32 = 5;
    /// The GDN projection's channels: value plus two key widths.
    pub const CHANNELS: u32 = 6;
    pub const HEADS: u32 = 7;
    pub const HEADS2: u32 = 8;
    pub const COUNT: usize = 9;
}

/// The graph's buffers, in order.
pub mod buffer {
    pub const RESIDUAL: u32 = 0;
    pub const SCALES: u32 = 1;
    pub const NORMALIZED: u32 = 2;
    pub const LOW_RANK: u32 = 3;
    pub const LOW_RANK_BF16: u32 = 4;
    pub const GATED: u32 = 5;
    pub const MIXED: u32 = 6;
    pub const MIXED_BF16: u32 = 7;
    pub const MIXED_F16: u32 = 8;
    pub const MIXED_LOW: u32 = 9;
    pub const INJECTION: u32 = 10;
    pub const QKV: u32 = 11;
    pub const Z: u32 = 12;
    pub const AB: u32 = 13;
    pub const GATE: u32 = 14;
    pub const BETA: u32 = 15;
    pub const CONVOLVED: u32 = 16;
    pub const VALUE: u32 = 17;
    pub const VALUE_F16: u32 = 18;
    pub const OUTPUT: u32 = 19;
    pub const SCRATCH: u32 = 20;
    pub const CHUNKS: u32 = 21;
}

/// The GDN recurrence's scratch, which Strata sizes once (64 MiB).
const SCRATCH_BYTES: u32 = 64 << 20;
/// A GDN chunk's workspace a head: two 32x32 blocks and 32 values.
const CHUNK_WORDS: u32 = 2 * 32 * 32 + 32;

struct Writer {
    facts: [u32; fact::COUNT],
    buffers: [BufferSpec; 32],
    buffer_count: usize,
    stages: [StageSpec; 16],
    stage_count: usize,
    names: [u8; 2048],
    name_bytes: usize,
}

impl Writer {
    fn name(&mut self, s: &str) -> Result<u32> {
        let at = self.name_bytes;
        let end = at + s.len() + 1;
        if end > self.names.len() {
            return Err(Error::Capacity);
        }
        self.names[at..at + s.len()].copy_from_slice(s.as_bytes());
        self.names[at + s.len()] = 0;
        self.name_bytes = end;
        Ok(at as u32)
    }
    fn buffer(&mut self, index: u32, name: &str, element: u32, dims: [Term; 3]) -> Result<()> {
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
    fn stage(
        &mut self,
        op: &str,
        first: u32,
        last: u32,
        every: u32,
        residues: u32,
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
            count: operands.len() as u32,
            operands: list,
        };
        self.stage_count += 1;
        Ok(())
    }
    fn finish(&self, out: &mut [u8]) -> Result<usize> {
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
        let mut at = 0usize;
        let mut put = |bytes: &[u8]| -> Result<()> {
            let end = at + bytes.len();
            out.get_mut(at..end)
                .ok_or(Error::Capacity)?
                .copy_from_slice(bytes);
            at = end;
            Ok(())
        };
        put(bytes_of(&header))?;
        for f in self.facts {
            put(&f.to_le_bytes())?;
        }
        for b in &self.buffers[..self.buffer_count] {
            put(bytes_of(b))?;
        }
        for s in &self.stages[..self.stage_count] {
            put(bytes_of(s))?;
        }
        put(&self.names[..names])?;
        Ok(at)
    }
}

fn bytes_of<T: Copy>(v: &T) -> &[u8] {
    // Safety: a plain `repr(C)` record of integers viewed as its own bytes.
    unsafe { core::slice::from_raw_parts((v as *const T).cast::<u8>(), core::mem::size_of::<T>()) }
}

const fn b(index: u32) -> Operand {
    Operand {
        kind: Operand::BUFFER,
        index,
    }
}
const fn c(value: u32) -> Operand {
    Operand {
        kind: Operand::CONSTANT,
        index: value,
    }
}

/// The attention halves of Flash's GDN layers, for the Image's geometry,
/// into `out`; returns the graph's bytes.
pub fn attention_halves(g: &Geometry, out: &mut [u8]) -> Result<usize> {
    if g.layers == 0 || g.attention_interval < 2 || g.attention_interval > 32 {
        return Err(Error::Invalid);
    }
    let channels =
        g.hk.checked_mul(g.s)
            .and_then(|k| k.checked_mul(2))
            .and_then(|k| k.checked_add(g.zv))
            .ok_or(Error::Invalid)?;
    let mut w = Writer {
        facts: [
            g.layers,
            g.n,
            g.hc,
            g.lr,
            g.n.checked_mul(g.hc).ok_or(Error::Invalid)?,
            g.zv,
            channels,
            g.hv,
            g.hv.checked_mul(2).ok_or(Error::Invalid)?,
        ],
        buffers: [BufferSpec::default(); 32],
        buffer_count: 0,
        stages: [StageSpec::default(); 16],
        stage_count: 0,
        names: [0; 2048],
        name_bytes: 0,
    };
    let one = Term::constant(1);
    let rows = Term::rows();
    let f = Term::fact;
    use buffer as B;
    w.buffer(B::RESIDUAL, "residual", 4, [rows, f(fact::WIDE), one])?;
    w.buffer(B::SCALES, "scales", 4, [rows, f(fact::STREAMS), one])?;
    w.buffer(B::NORMALIZED, "normalized", 2, [rows, f(fact::WIDE), one])?;
    w.buffer(B::LOW_RANK, "low_rank", 4, [rows, f(fact::LOW_RANK), one])?;
    w.buffer(
        B::LOW_RANK_BF16,
        "low_rank_bf16",
        2,
        [rows, f(fact::LOW_RANK), one],
    )?;
    w.buffer(B::GATED, "gated", 4, [rows, f(fact::WIDE), one])?;
    w.buffer(B::MIXED, "mixed", 4, [rows, f(fact::HIDDEN), one])?;
    w.buffer(B::MIXED_BF16, "mixed_bf16", 2, [rows, f(fact::HIDDEN), one])?;
    w.buffer(B::MIXED_F16, "mixed_f16", 2, [rows, f(fact::HIDDEN), one])?;
    w.buffer(B::MIXED_LOW, "mixed_low", 2, [rows, f(fact::HIDDEN), one])?;
    w.buffer(B::INJECTION, "injection", 4, [rows, Term::constant(8), one])?;
    w.buffer(B::QKV, "qkv", 4, [rows, f(fact::CHANNELS), one])?;
    w.buffer(B::Z, "z", 4, [rows, f(fact::VALUE), one])?;
    w.buffer(B::AB, "ab", 4, [rows, f(fact::HEADS2), one])?;
    w.buffer(B::GATE, "gate", 4, [rows, f(fact::HEADS), one])?;
    w.buffer(B::BETA, "beta", 4, [rows, f(fact::HEADS), one])?;
    w.buffer(B::CONVOLVED, "convolved", 4, [rows, f(fact::CHANNELS), one])?;
    w.buffer(B::VALUE, "value", 4, [rows, f(fact::VALUE), one])?;
    w.buffer(B::VALUE_F16, "value_f16", 2, [rows, f(fact::VALUE), one])?;
    w.buffer(B::OUTPUT, "output", 4, [rows, f(fact::HIDDEN), one])?;
    w.buffer(B::SCRATCH, "scratch", SCRATCH_BYTES, [one, one, one])?;
    w.buffer(
        B::CHUNKS,
        "chunks",
        4,
        [
            Term::blocks(32),
            f(fact::HEADS),
            Term::constant(CHUNK_WORDS),
        ],
    )?;
    let last = g.layers - 1;
    let every = g.attention_interval;
    // A GDN layer is every layer but the last of each interval. Counted from
    // layer 1, that last layer is remainder `every - 2`.
    let all = u32::MAX >> (32 - every);
    let gdn = all & !(1 << (every - 1));
    let gdn_from_one = all & !(1 << (every - 2));
    let read = |normalized: u32| {
        [
            c(0),
            c(normalized),
            b(B::RESIDUAL),
            b(B::SCALES),
            b(B::NORMALIZED),
            b(B::LOW_RANK),
            b(B::LOW_RANK_BF16),
            b(B::GATED),
            b(B::MIXED),
            b(B::MIXED_BF16),
            b(B::MIXED_F16),
            b(B::MIXED_LOW),
            b(B::INJECTION),
        ]
    };
    // Layer 0 reads the embedding unnormalized; every later attention half
    // reads the norm the previous layer's feed-forward write fused in.
    w.stage("hc_read", 0, 0, 0, 0, &read(0))?;
    if last > 0 {
        w.stage("hc_read", 1, last, every, gdn_from_one, &read(1))?;
    }
    w.stage(
        "gdn",
        0,
        last,
        every,
        gdn,
        &[
            b(B::MIXED_BF16),
            b(B::MIXED_LOW),
            b(B::MIXED_F16),
            b(B::QKV),
            b(B::Z),
            b(B::AB),
            b(B::GATE),
            b(B::BETA),
            b(B::CONVOLVED),
            b(B::VALUE),
            b(B::VALUE_F16),
            b(B::OUTPUT),
            b(B::SCRATCH),
            b(B::CHUNKS),
        ],
    )?;
    // The write adds the half's output back into the streams and fuses the
    // feed-forward half's norm of the same layer.
    w.stage(
        "hc_write",
        0,
        last,
        every,
        gdn,
        &[
            c(0),
            b(B::RESIDUAL),
            b(B::OUTPUT),
            b(B::INJECTION),
            c(1),
            c(0),
            c(1),
            b(B::SCALES),
            b(B::NORMALIZED),
        ],
    )?;
    w.finish(out)
}
