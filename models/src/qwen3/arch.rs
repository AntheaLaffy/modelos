// SPDX-License-Identifier: MIT
//! Dense Qwen architecture data over the owner's existing Tensor ports.
use super::{forward::Op, native::model::ForwardConfig};
use modelos_core::{
    model::graph::{Operand, PassShape, ShapeClass, ShapeClassId, Writer},
    Error, Result,
};

pub const GRAPH_BYTES: usize = 8 << 10;
/// Revision of the dense graph contract used to retain a recorded Program.
pub const DENSE_GRAPH_VERSION: u64 = 1;
/// Revision of the Qwen token/head/sample ABI consumed by the dense graph.
pub const DENSE_VOCABULARY_ABI: u32 = 1;
/// The complete one-row dense decode and sampling pass already implemented by
/// the original native Program. Wider and prompt geometries keep their current
/// complete path until their fixed binding is installed as well.
pub const DENSE_DECODE_CLASS: ShapeClassId = ShapeClassId(1);
const DENSE_DECODE_PASSES: [PassShape; 1] = [PassShape {
    id: 0,
    rows: 1,
    // Segment zero is the transformer and segment one is select/head/sample.
    segments: 0b11,
}];
const DENSE_SHAPES: [ShapeClass<'static>; 1] = [ShapeClass {
    id: DENSE_DECODE_CLASS,
    passes: &DENSE_DECODE_PASSES,
}];

pub fn dense_shapes() -> &'static [ShapeClass<'static>] {
    &DENSE_SHAPES
}
pub(super) mod live {
    pub const IDS: u32 = 0;
    pub const POSITIONS: u32 = 1;
    pub const SLOTS: u32 = 2;
    pub const LENGTHS: u32 = 3;
    pub const INDPTR: u32 = 4;
    pub const INDICES: u32 = 5;
    pub const SPLITS: u32 = 6;
    pub const UNEVEN: u32 = 7;
    pub const RESIDUAL: u32 = 8;
    pub const HIDDEN: u32 = 9;
    pub const QKV: u32 = 10;
    pub const ATTENTION: u32 = 11;
    pub const GATE_UP: u32 = 12;
    pub const ACTIVATION: u32 = 13;
    pub const MID: u32 = 14;
    pub const LSE: u32 = 15;
    pub const PARTIAL: u32 = 16;
    pub const SELECTED: u32 = 17;
    pub const LOGITS: u32 = 18;
    pub const TOKENS: u32 = 19;
    pub const ROPE: u32 = 20;
    pub const LOGITS_F32: u32 = 21;
    pub const COUNTERS: u32 = 22;
    pub const QO: u32 = 23;
    pub const KEY: u32 = 24;
    pub const VALUE: u32 = 25;
}
pub(super) mod weight {
    pub const EMBEDDING: u32 = 0;
    pub const FINAL_NORM: u32 = 1;
    pub const HEAD: u32 = 2;
    pub const INPUT_NORM: u32 = 3;
    pub const QKV: u32 = 4;
    pub const QUERY_NORM: u32 = 5;
    pub const KEY_NORM: u32 = 6;
    pub const OUTPUT: u32 = 7;
    pub const POST_NORM: u32 = 8;
    pub const GATE_UP: u32 = 9;
    pub const DOWN: u32 = 10;
}
macro_rules! l {
    ($index:expr) => {
        Operand {
            kind: Operand::LIVE,
            index: $index,
        }
    };
}
macro_rules! w {
    ($index:expr) => {
        Operand {
            kind: Operand::WEIGHT,
            index: $index,
        }
    };
}
pub(super) fn arguments(op: Op) -> &'static [Operand] {
    use live::*;
    match op {
        Op::Embedding => &[l!(IDS), l!(RESIDUAL), w!(weight::EMBEDDING)],
        Op::Metadata => &[l!(LENGTHS), l!(SPLITS), l!(UNEVEN)],
        Op::InputNorm => &[l!(RESIDUAL), l!(HIDDEN), w!(weight::INPUT_NORM)],
        Op::Qkv => &[l!(HIDDEN), w!(weight::QKV), l!(QKV), l!(PARTIAL)],
        Op::Attention => &[
            l!(QKV),
            w!(weight::QUERY_NORM),
            w!(weight::KEY_NORM),
            l!(ROPE),
            l!(POSITIONS),
            l!(KEY),
            l!(VALUE),
            l!(SLOTS),
            l!(INDPTR),
            l!(INDICES),
            l!(SPLITS),
            l!(UNEVEN),
            l!(MID),
            l!(LSE),
            l!(ATTENTION),
            l!(QO),
        ],
        Op::Output => &[l!(ATTENTION), w!(weight::OUTPUT), l!(HIDDEN), l!(PARTIAL)],
        Op::PostNorm => &[l!(HIDDEN), l!(RESIDUAL), w!(weight::POST_NORM)],
        Op::GateUp => &[l!(HIDDEN), w!(weight::GATE_UP), l!(GATE_UP), l!(PARTIAL)],
        Op::Activation => &[l!(GATE_UP), l!(ACTIVATION)],
        Op::Down => &[l!(ACTIVATION), w!(weight::DOWN), l!(HIDDEN), l!(PARTIAL)],
        Op::Residual => &[], // residual addition is fused into the next norm
        Op::FinalNorm => &[l!(HIDDEN), l!(RESIDUAL), w!(weight::FINAL_NORM)],
        Op::Select => &[l!(HIDDEN), l!(SELECTED)],
        Op::Head => &[l!(SELECTED), w!(weight::HEAD), l!(LOGITS), l!(PARTIAL)],
        Op::Sample => &[l!(LOGITS), l!(LOGITS_F32), l!(COUNTERS), l!(TOKENS)],
    }
}
/// No new arena: NativeRounds already charges and binds these workspace/KV
/// Tensors. The graph declares their edges as LIVE ports, and layer weights
/// as WEIGHT roles. It changes neither placement nor original factory ABIs.
fn write_forward(
    layers: u32,
    rows: u32,
    hidden: u32,
    intermediate: u32,
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    requests: u32,
    outputs: u32,
    out: &mut [u8],
) -> Result<usize> {
    if layers == 0 || rows == 0 || requests == 0 || outputs == 0 {
        return Err(Error::Invalid);
    }
    let mut writer = Writer::<9, 0, 15, 256>::new([
        layers,
        rows,
        hidden,
        intermediate,
        query_heads,
        kv_heads,
        head_dim,
        requests,
        outputs,
    ]);
    for op in [Op::Embedding, Op::Metadata] {
        writer.stage(op.name(), 0, 0, 0, 0, 0, arguments(op))?;
    }
    for op in [
        Op::InputNorm,
        Op::Qkv,
        Op::Attention,
        Op::Output,
        Op::PostNorm,
        Op::GateUp,
        Op::Activation,
        Op::Down,
        Op::Residual,
    ] {
        writer.stage(op.name(), 0, layers - 1, 1, 1, 0, arguments(op))?;
    }
    writer.stage(
        Op::FinalNorm.name(),
        layers,
        layers,
        0,
        0,
        0,
        arguments(Op::FinalNorm),
    )?;
    for op in [Op::Select, Op::Head, Op::Sample] {
        writer.stage(op.name(), layers, layers, 0, 0, 1, arguments(op))?;
    }
    writer.finish(out)
}

pub fn forward(config: &ForwardConfig, outputs: u32, out: &mut [u8]) -> Result<usize> {
    write_forward(
        config.layer_count,
        config.rows,
        config.hidden_size,
        config.intermediate_size,
        config.query_heads,
        config.kv_heads,
        config.head_dim,
        config.outputs,
        outputs,
        out,
    )
}

/// Emit the fixed graph declaration for the dense B1 decode shape. Addresses,
/// mappings and writable slots remain runtime operands; these bytes contain
/// only Image geometry and external role declarations.
pub fn dense_decode(
    layers: u32,
    hidden: u32,
    intermediate: u32,
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    out: &mut [u8],
) -> Result<usize> {
    write_forward(
        layers,
        1,
        hidden,
        intermediate,
        query_heads,
        kv_heads,
        head_dim,
        1,
        1,
        out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use modelos_core::model::graph::{visit_declared_ports, Graph};

    #[test]
    fn dense_decode_declares_the_complete_one_row_native_pass() {
        let mut bytes = [0; GRAPH_BYTES];
        let used = dense_decode(32, 4096, 11_008, 32, 8, 128, &mut bytes).unwrap();
        let graph = Graph::parse(&bytes[..used])
            .unwrap()
            .with_shape_classes(dense_shapes())
            .unwrap()
            .with_template_revision(DENSE_GRAPH_VERSION, DENSE_VOCABULARY_ABI)
            .unwrap();
        let shape = graph.shape_class(DENSE_DECODE_CLASS).unwrap();
        assert_eq!(shape.passes, &DENSE_DECODE_PASSES);
        assert_eq!(graph.stages(), Op::ALL.len() as u32);
        let image = modelos_core::resources::ObjectId {
            namespace: 7,
            slot: 3,
            generation: 11,
        };
        let key = graph.template_key(image, DENSE_DECODE_CLASS).unwrap();
        assert_eq!(key.graph_version, DENSE_GRAPH_VERSION);
        assert_eq!(key.vocabulary_abi, DENSE_VOCABULARY_ABI);

        let mut ports = 0;
        visit_declared_ports(&graph, DENSE_DECODE_CLASS, 0, 0..33, |_, _| {
            ports += 1;
            Ok(())
        })
        .unwrap();
        assert!(ports > graph.stages() as usize);
    }
}
