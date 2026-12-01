// SPDX-License-Identifier: MIT
//! PLE between the layer-0 boundary write and layer-1 attention, composed by
//! the existing OS graph walker. Snapshots remain live through state Commit.
use super::*;
use modelos_core::model::graph::Writer;
pub mod decode_ple_buffer {
    pub const INPUT: u32 = 0;
    pub const KEY: u32 = 1;
    pub const VALUE: u32 = 2;
    pub const KEY_NORM: u32 = 3;
    pub const NORMALIZED: u32 = 4;
    pub const GATE: u32 = 5;
    pub const GATED: u32 = 6;
    pub const CONV: u32 = 7;
    pub const SNAPSHOTS: u32 = 8;
}
pub fn decode_ple(model: &Model<'_>, out: &mut [u8]) -> Result<usize> {
    use decode_ple_buffer::*;
    let g = model.geometry();
    let d = g.n.checked_mul(g.hc).ok_or(Error::Capacity)?;
    let history = d.checked_mul(9).ok_or(Error::Capacity)?;
    let mut w = Writer::<4, 9, 2, 256>::new([g.n, d, g.hc, history]);
    let one = Term::constant(1);
    for (index, name, rows, columns) in [
        (INPUT, "ple_input", Term::rows(), 0),
        (KEY, "ple_key", Term::rows(), 1),
        (VALUE, "ple_value", Term::rows(), 0),
        (KEY_NORM, "ple_key_norm", one, 1),
        (NORMALIZED, "ple_normalized", one, 1),
        (GATE, "ple_gate", one, 2),
        (GATED, "ple_gated", one, 1),
        (CONV, "ple_conv", one, 1),
        (SNAPSHOTS, "ple_history_snapshots", Term::rows(), 3),
    ] {
        w.buffer(index, name, 4, [rows, Term::fact(columns), one])?;
    }
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };

    for (op, segment, operands) in [
        (
            "mapped_i32",
            segment::ATTENTION,
            &[live(super::super::vocabulary::PLE_INPUT), b(INPUT)] as &[_],
        ),
        (
            "native_ple",
            segment::ATTENTION,
            &[
                b(INPUT),
                live(super::super::vocabulary::NATIVE_RESIDUAL),
                b(KEY),
                b(VALUE),
                b(KEY_NORM),
                b(NORMALIZED),
                b(GATE),
                b(GATED),
                b(CONV),
                b(SNAPSHOTS),
            ],
        ),
    ] {
        w.stage(op, 1, 1, 0, 0, segment, operands)?;
    }
    w.finish(out)
}
