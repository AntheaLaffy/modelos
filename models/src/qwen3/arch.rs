// SPDX-License-Identifier: MIT
//! Dense Qwen architecture data over the owner's existing Tensor ports.
use super::{forward::Op, native::model::ForwardConfig};
use modelos_core::{
    model::graph::{Operand, Writer},
    Error, Result,
};

pub const GRAPH_BYTES: usize = 8 << 10;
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
pub fn forward(config: &ForwardConfig, outputs: u32, out: &mut [u8]) -> Result<usize> {
    let layers = config.layer_count;
    if layers == 0 || config.rows == 0 || outputs == 0 {
        return Err(Error::Invalid);
    }
    let mut writer = Writer::<9, 0, 15, 256>::new([
        layers,
        config.rows,
        config.hidden_size,
        config.intermediate_size,
        config.query_heads,
        config.kv_heads,
        config.head_dim,
        config.outputs,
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
