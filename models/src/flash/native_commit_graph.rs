// SPDX-License-Identifier: MIT
//! Native accepted-prefix graph. The owner fences every body/MTP producer
//! before recording this suffix and publishes Versions only after it drains.
use super::*;
use crate::flash::vocabulary as V;
use modelos_core::model::graph::Writer;

pub fn decode_commit(model: &Model<'_>, out: &mut [u8]) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if g.layers == 0 || g.attention_interval < 2 {
        return Err(Error::Invalid);
    }
    let mut w = Writer::<0, 0, 50, 2048>::new([]);
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    w.stage(
        "mapped_i32",
        0,
        0,
        0,
        0,
        segment::COMMIT,
        &[live(V::NATIVE_COMMIT_HOST), live(V::NATIVE_COMMIT_RECORDS)],
    )?;
    for layer in 0..g.layers {
        if layer % g.attention_interval == g.attention_interval - 1 {
            w.stage(
                "native_qsa_commit",
                layer,
                layer,
                0,
                0,
                segment::COMMIT,
                &[
                    live(V::NATIVE_COMMIT_RECORDS),
                    live(V::NATIVE_COMMIT_INDEX),
                    live(V::NATIVE_COMMIT_SNAPSHOT),
                ],
            )?;
        } else {
            w.stage(
                "native_gdn_commit",
                layer,
                layer,
                0,
                0,
                segment::COMMIT,
                &[
                    live(V::NATIVE_COMMIT_RECORDS),
                    live(V::NATIVE_COMMIT_QKV),
                    live(V::NATIVE_COMMIT_CONVOLVED),
                    live(V::NATIVE_COMMIT_GATE),
                    live(V::NATIVE_COMMIT_BETA),
                ],
            )?;
        }
    }
    w.stage(
        "native_ple_commit",
        g.layers - 1,
        g.layers - 1,
        0,
        0,
        segment::COMMIT,
        &[live(V::NATIVE_COMMIT_RECORDS), live(V::NATIVE_COMMIT_PLE)],
    )?;
    w.finish(out)
}
