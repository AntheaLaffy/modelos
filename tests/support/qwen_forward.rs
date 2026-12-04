// SPDX-License-Identifier: MIT
use crate::{graph, recipe};
use modelos_core::gpu::program::Step;
use modelos_models::qwen3::native::model::Forward;

pub fn recipes() -> modelos_models::qwen3::native::program::Recipe<'static> {
    static BYTES: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(recipe::matrix);
    modelos_models::qwen3::native::program::Recipe::parse(&BYTES).unwrap()
}
pub fn build(
    f: &Forward,
    last: &[u32],
    sample: bool,
    mut sink: impl FnMut(Step<'_>) -> modelos_core::gpu::Result<()>,
) -> modelos_core::gpu::Result<()> {
    let arch = graph::dense(f.config.layer_count, f.config.hidden_size, f.config.intermediate_size, f.config.query_heads, f.config.kv_heads, f.config.head_dim, f.config.rows, f.config.outputs);
    let graph = modelos_core::model::graph::Graph::parse(&arch).unwrap();
    let segments = if sample { 0b11 } else { 0b01 };
    modelos_core::model::graph::compose(
        &graph,
        f,
        0..f.config.layer_count + 1,
        segments,
        f.config.rows,
        (0, &[]),
        |_| modelos_core::gpu::Error::Invalid,
        |op, layer, _, o| if op == "select" {
            let bytes = u64::from(f.config.hidden_size) * 2;
            if sample && !(f.config.selected == f.config.hidden + u64::from(last[0]) * bytes
                && last.windows(2).all(|r| r[1] == r[0] + 1)) {
                for (i, &row) in last.iter().enumerate() {
                    sink(Step::Copy { source: f.config.hidden + u64::from(row) * bytes,
                        destination: f.config.selected + i as u64 * bytes, bytes: bytes as u32 })?;
                }
            }
            Ok(())
        } else { f.lower(&recipes(), ((1.0 / f64::from(f.config.head_dim).sqrt()) as f32).to_bits(), last, sample, op, layer, o, &mut |step, _| sink(step)) },
    )
    .map(|_| ())
}
