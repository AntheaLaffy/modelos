// SPDX-License-Identifier: MIT
//! The dense graph resolves the existing owner's ports into original lowerers.
use super::{
    arch,
    forward::Op,
    native::{model::Forward, Error, Result},
};
use core::cell::{Cell, RefCell};
use modelos_core::model::graph::{self, Graph, Places, Resolved, Vocabulary};

struct Native<'f, 'a, F> {
    forward: &'f Forward<'a>,
    outputs: u32,
    lower: RefCell<F>,
    failure: Cell<Option<Error>>,
}
fn product(values: &[u64]) -> modelos_core::Result<u64> {
    values.iter().try_fold(1u64, |a, &b| {
        a.checked_mul(b).ok_or(modelos_core::Error::Capacity)
    })
}
impl<F> Places for Native<'_, '_, F> {
    fn weight(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        use arch::weight::*;
        let f = self.forward;
        let h = u64::from(f.hidden_size);
        let d = u64::from(f.head_dim);
        let q = u64::from(f.query_heads) * d;
        let kv = u64::from(f.kv_heads) * d;
        let intermediate = u64::from(f.intermediate_size);
        let vocab = u64::from(f.vocab_size);
        let (address, shape) = match role {
            EMBEDDING => (f.embedding, [vocab, h]),
            FINAL_NORM => (f.final_norm, [1, h]),
            HEAD => (f.head, [vocab, h]),
            _ => {
                let l = f
                    .layers
                    .get(layer as usize)
                    .ok_or(modelos_core::Error::Invalid)?;
                match role {
                    INPUT_NORM => (l.input_norm, [1, h]),
                    QKV => (l.qkv_weight, [q + 2 * kv, h]),
                    QUERY_NORM => (l.q_norm, [1, d]),
                    KEY_NORM => (l.k_norm, [1, d]),
                    OUTPUT => (l.output_weight, [h, q]),
                    POST_NORM => (l.post_norm, [1, h]),
                    GATE_UP => (l.gate_up_weight, [2 * intermediate, h]),
                    DOWN => (l.down_weight, [h, intermediate]),
                    _ => return Err(modelos_core::Error::Invalid),
                }
            }
        };
        Ok((address, product(&[shape[0], shape[1], 2])?))
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        Err(modelos_core::Error::Invalid)
    }
    fn live(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        use arch::live::*;
        let f = self.forward;
        let rows = u64::from(f.rows);
        let requests = u64::from(f.outputs);
        let outputs = u64::from(self.outputs);
        let h = u64::from(f.hidden_size);
        let q = u64::from(f.query_heads) * u64::from(f.head_dim);
        let kv = u64::from(f.kv_heads) * u64::from(f.head_dim);
        let intermediate = u64::from(f.intermediate_size);
        let vocab = u64::from(f.vocab_size);
        let (address, shape) = match role {
            IDS => (f.ids, [rows, 1, 4]),
            POSITIONS => (f.positions, [rows, 1, 4]),
            SLOTS => (f.slots, [rows, 1, 4]),
            LENGTHS => (f.lengths, [requests, 1, 4]),
            INDPTR => (f.indptr, [requests + 2, 1, 4]),
            SPLITS => (f.splits, [requests, 1, 4]),
            UNEVEN => (f.uneven, [requests, 1, 4]),
            RESIDUAL => (f.residual, [rows, h, 2]),
            HIDDEN => (f.hidden, [rows, h, 2]),
            QKV => (f.qkv, [rows, q + 2 * kv, 2]),
            ATTENTION => (f.attention, [rows, q, 2]),
            GATE_UP => (f.gate_up, [rows, intermediate, 4]),
            ACTIVATION => (f.activation, [rows, intermediate, 2]),
            MID => (
                f.mid,
                [
                    requests,
                    q * u64::from(super::native::attention::MAX_KV_SPLITS),
                    4,
                ],
            ),
            LSE => (
                f.lse,
                [
                    requests,
                    u64::from(f.query_heads) * u64::from(super::native::attention::MAX_KV_SPLITS),
                    4,
                ],
            ),
            SELECTED => (f.selected, [outputs, h, 2]),
            LOGITS => (f.logits, [outputs, vocab, 2]),
            LOGITS_F32 => (f.logits_f32, [outputs, vocab, 4]),
            COUNTERS => (f.counters, [outputs, 1, 8]),
            TOKENS => (f.tokens, [outputs, 1, 8]),
            QO => (f.qo, [requests + 1, 1, 4]),
            KEY | VALUE => {
                let l = f
                    .layers
                    .get(layer as usize)
                    .ok_or(modelos_core::Error::Invalid)?;
                (if role == KEY { l.k } else { l.v }, [f.kv_slots, kv, 2])
            }
            // These are opaque owner-held ports. The current causal map,
            // rotary table and selected matrix factory define their extents;
            // this graph grants no additional range or mapping authority.
            INDICES => (f.indices, [0, 0, 0]),
            ROPE => (f.rope, [0, 0, 0]),
            PARTIAL => (f.partial, [0, 0, 0]),
            _ => return Err(modelos_core::Error::Invalid),
        };
        Ok((address, product(&shape)?))
    }
}
impl<F: FnMut(Op, usize) -> Result<()>> Vocabulary for Native<'_, '_, F> {
    fn emit(
        &self,
        name: &str,
        layer: u32,
        rows: u32,
        operands: &[Resolved],
    ) -> modelos_core::Result<()> {
        let result = (|| {
            let op = Op::named(name).ok_or(Error::Invalid)?;
            let arguments = arch::arguments(op);
            if rows != self.forward.rows || arguments.len() != operands.len() {
                return Err(Error::Invalid);
            }
            for (arg, value) in arguments.iter().zip(operands) {
                let expected = match arg.kind {
                    graph::Operand::LIVE => self.live(layer, arg.index),
                    graph::Operand::WEIGHT => self.weight(layer, arg.index),
                    _ => return Err(Error::Invalid),
                }
                .map_err(|_| Error::Bounds)?;
                if (value.kind, value.value, value.bytes) != (arg.kind, expected.0, expected.1) {
                    return Err(Error::Invalid);
                }
            }
            (self.lower.borrow_mut())(op, layer as usize)
        })();
        result.map_err(|error| {
            self.failure.set(Some(error));
            modelos_core::Error::Engine
        })
    }
}
pub fn compose(
    forward: &Forward<'_>,
    outputs: u32,
    sample: bool,
    lower: impl FnMut(Op, usize) -> Result<()>,
) -> Result<()> {
    let mut data = [0u8; arch::GRAPH_BYTES];
    let n = arch::forward(&forward.config, outputs, &mut data).map_err(|_| Error::Invalid)?;
    let graph = Graph::parse(&data[..n]).map_err(|_| Error::Invalid)?;
    let native = Native {
        forward,
        outputs,
        lower: RefCell::new(lower),
        failure: Cell::new(None),
    };
    let end = forward.layer_count.checked_add(1).ok_or(Error::Bounds)?;
    graph::compose(
        &graph,
        &native,
        &native,
        0..end,
        if sample { 3 } else { 1 },
        forward.rows,
        0,
    )
    .map(|_| ())
    .map_err(|_| native.failure.take().unwrap_or(Error::Invalid))
}
