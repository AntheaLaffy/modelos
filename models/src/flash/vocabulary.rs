// SPDX-License-Identifier: MIT
//! Flash's operations as a kernel vocabulary for the OS's one composer
//! (`modelos_core::model::graph`, design.md §5 "Per-model code").
//!
//! Each operation a graph names is one of Flash's stage builders: the graph
//! hands it resolved operands in the order its stage lists them, and the
//! builder emits its original launches into the round being recorded. The
//! order of operations, the buffers between them and the layers they run on
//! are the graph's; nothing here walks layers (`docs/todo.md` item 4).
use super::{
    gdn::{Buffers as GdnBuffers, Gdn},
    hc::{Buffers as HcBuffers, Half, Next, Read, Write},
    program::{self, Call, Program, Registry},
    qsa::{Buffers as QsaBuffers, PositionRows, Qsa},
    Model,
};
use core::cell::{Cell, RefCell};
use modelos_core::image::BankBinding;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::model::graph::{compose, Graph, Places, Resolved};
use modelos_core::{
    gpu::{self, execution::Key, page_tables::Mapping, program::Storage},
    Work,
};

/// The operations this vocabulary registers.
pub const OPERATIONS: [&str; 4] = ["hc_read", "gdn", "qsa", "hc_write"];

struct Vocabulary<'s, 'a, 'image> {
    model: &'a Model<'image>,
    bank: &'a BankBinding<'a>,
    batch: &'a [Work],
    operands: &'a [&'a Mapping],
    private: [MappedRange<'a>; 3],
    sink: RefCell<&'s mut dyn FnMut(Call<'_>) -> gpu::Result<()>>,
    /// The round's QSA position records, published by the caller.
    positions: Option<PositionRows<'a>>,
    failure: Cell<Option<gpu::Error>>,
}

fn half(value: u64) -> gpu::Result<Half> {
    match value {
        0 => Ok(Half::Attention),
        1 => Ok(Half::Ffn),
        _ => Err(gpu::Error::Invalid),
    }
}

impl<'a> Vocabulary<'_, 'a, '_> {
    /// Operand `i` as the retained mapping range it names.
    fn range(&self, o: &[Resolved], i: usize) -> gpu::Result<MappedRange<'a>> {
        let r = o.get(i).ok_or(gpu::Error::Invalid)?;
        program::locate(self.operands, r.value, r.bytes)
    }
    fn emit_inner(&self, op: &str, layer: u32, rows: u32, o: &[Resolved]) -> gpu::Result<()> {
        let range = |i: usize| self.range(o, i);
        let value =
            |i: usize| -> gpu::Result<u64> { Ok(o.get(i).ok_or(gpu::Error::Invalid)?.value) };
        let mut sink = self.sink.borrow_mut();
        match op {
            "hc_read" => {
                let p = Read {
                    layer,
                    half: half(value(0)?)?,
                    rows,
                    normalized: value(1)? != 0,
                    buffers: HcBuffers {
                        residual: range(2)?,
                        scales: range(3)?,
                        normalized: range(4)?,
                        low_rank: range(5)?,
                        low_rank_bf16: range(6)?,
                        gated: Some(range(7)?),
                        mixed: range(8)?,
                        mixed_bf16: range(9)?,
                        mixed_f16: range(10)?,
                        mixed_low: range(11)?,
                        injection: range(12)?,
                    },
                };
                self.model
                    .hc_read_calls(&p, &self.private, self.batch, self.operands, &mut **sink)
            }
            "gdn" => {
                let p = Gdn {
                    layer,
                    rows,
                    bank: self.bank,
                    buffers: GdnBuffers {
                        mixed_bf16: range(0)?,
                        mixed_low: Some(range(1)?),
                        mixed_f16: range(2)?,
                        qkv: range(3)?,
                        z: range(4)?,
                        ab: range(5)?,
                        gate: range(6)?,
                        beta: range(7)?,
                        convolved: range(8)?,
                        value: range(9)?,
                        value_f16: range(10)?,
                        output: range(11)?,
                        scratch: range(12)?,
                        chunks: Some(range(13)?),
                    },
                };
                self.model
                    .gdn_calls(&p, &self.private, self.batch, self.operands, &mut **sink)
            }
            "qsa" => {
                let p = Qsa {
                    layer,
                    rows,
                    position: self.batch.first().ok_or(gpu::Error::Invalid)?.position,
                    bank: self.bank,
                    positions: self.positions.ok_or(gpu::Error::Missing)?,
                    buffers: QsaBuffers {
                        mixed_f16: range(0)?,
                        mixed_bf16: range(1)?,
                        mixed_low: Some(range(2)?),
                        key: range(3)?,
                        value: range(4)?,
                        query_gate: range(5)?,
                        query: range(6)?,
                        index_key: range(7)?,
                        index_query: range(8)?,
                        scores: range(9)?,
                        ids: range(10)?,
                        attention: range(11)?,
                        attention_f16: range(12)?,
                        output: range(13)?,
                        scratch: range(14)?,
                    },
                };
                self.model
                    .qsa_calls(&p, &self.private, self.batch, self.operands, &mut **sink)
            }
            "hc_write" => {
                let next = if value(4)? != 0 {
                    let delta = u32::try_from(value(5)?).map_err(|_| gpu::Error::Invalid)?;
                    Some(Next {
                        layer: layer.checked_add(delta).ok_or(gpu::Error::Invalid)?,
                        half: half(value(6)?)?,
                        scales: range(7)?,
                        normalized: range(8)?,
                    })
                } else {
                    None
                };
                let p = Write {
                    layer,
                    half: half(value(0)?)?,
                    rows,
                    residual: range(1)?,
                    value: range(2)?,
                    injection: range(3)?,
                    next,
                };
                self.model
                    .hc_write_calls(&p, &self.private, self.batch, self.operands, &mut **sink)
            }
            _ => Err(gpu::Error::Unsupported),
        }
    }
}

impl modelos_core::model::graph::Vocabulary for Vocabulary<'_, '_, '_> {
    fn emit(
        &self,
        op: &str,
        layer: u32,
        rows: u32,
        operands: &[Resolved],
    ) -> modelos_core::Result<()> {
        self.emit_inner(op, layer, rows, operands).map_err(|error| {
            self.failure.set(Some(error));
            modelos_core::Error::Invalid
        })
    }
}

impl<'image> Model<'image> {
    /// A round composed by the OS's one composer from an architecture graph
    /// (`flash::arch`): the `layers` of it for `rows` rows, its buffers in the
    /// arena at `arena`, recorded into one Program over this Request's state
    /// `bank`, with the round's QSA position records when it has QSA layers.
    /// The arena and every weight the operations read are among `operands`.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_graph<'a>(
        &'a self,
        graph: &Graph<'_>,
        layers: core::ops::Range<u32>,
        rows: u32,
        arena: u64,
        places: &dyn Places,
        bank: &'a BankBinding<'a>,
        positions: Option<PositionRows<'a>>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> gpu::Result<Program<'a, 'image>> {
        let private = [storage.descriptors, storage.push, storage.signal];
        let program = self
            .record(registry, storage, key, batch, operands, |sink| {
                let vocabulary = Vocabulary {
                    model: self,
                    bank,
                    batch,
                    operands,
                    private,
                    sink: RefCell::new(sink),
                    positions,
                    failure: Cell::new(None),
                };
                match compose(graph, &vocabulary, places, layers, rows, arena) {
                    Ok(_) => Ok(()),
                    Err(_) => Err(vocabulary.failure.take().unwrap_or(gpu::Error::Invalid)),
                }
            })?
            .with_bank(bank);
        Ok(match positions {
            Some(rows) => program.with_metadata(rows.words()),
            None => program,
        })
    }
}
