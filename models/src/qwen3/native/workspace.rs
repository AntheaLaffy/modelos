// SPDX-License-Identifier: MIT
//! Image-sized native inference scratch and live forward arguments.
//! No allocation, transport, captured addresses, Work creation or execution.
use super::{
    model::{ForwardConfig, MAX_KV_SPLITS},
    Error, Result,
};
/// The original forward permits up to eight split-K down-projection partials.
/// This is the retained library recipe bound, not the Image attention split cap.
pub const DOWN_SPLITS: u32 = 8;
use crate::qwen::binding::Model;
use modelos_core::image::modules::Registry;

/// Offsets within one owner-held scratch Mapping. Attention's compiled stride
/// is eight even when the Image's numerical split maximum is smaller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceLayout {
    pub bytes: u64,
    pub rows: u32,
    pub outputs: u32,
    offsets: [u64; 15],
}
fn take(at: &mut u64, count: u64, width: u64) -> u64 {
    let start = (*at + 255) & !255;
    *at = start + count * width;
    start
}
impl WorkspaceLayout {
    /// Size the admitted Image envelope, without reserving any Request or KV.
    pub fn for_model(model: &Model<'_>) -> Result<Self> {
        let f = model.binding.directory().metadata();
        if f.rows == 0 || f.batch == 0 {
            return Err(Error::Invalid);
        }
        let (r, b, h) = (u64::from(f.rows), u64::from(f.batch), u64::from(f.hidden));
        let query = (u64::from(f.query_heads) * u64::from(f.head_dim));
        let kv = (u64::from(f.kv_heads) * u64::from(f.head_dim));
        let packed = (query + (kv * 2));
        let intermediate = u64::from(f.intermediate);
        let vocab = u64::from(f.vocab);
        let partial_rows = (r * intermediate);
        let down_partials = ((r * h) * u64::from(DOWN_SPLITS));
        let partial_outputs = (b * vocab);
        let mut at = 0;
        let mut offsets = [0; 15];
        for (offset, (count, width)) in offsets.iter_mut().zip([
            (b, 4), (b, 4), (r, h * 2), (r, h * 2), (r, packed * 2),
            (r, query * 2), (r, intermediate * 4), (r, intermediate * 2),
            // Only decode rows consume attention partials, with the compiled split stride.
            (b, query * u64::from(MAX_KV_SPLITS) * 4),
            (b, u64::from(f.query_heads) * u64::from(MAX_KV_SPLITS) * 4),
            (partial_rows.max(down_partials).max(partial_outputs), 4),
            (b, h * 2), (b, vocab * 2), (b, vocab * 4), (b, 8),
        ]) { *offset = take(&mut at, count, width); }
        Ok(Self { bytes: at.next_multiple_of(256), rows: f.rows, outputs: f.batch, offsets })
    }

    /// Bind the invariant forward arguments to the activation's actual Mapping.
    pub fn bind(
        &self,
        model: &Model<'_>,
        base: u64,
        kv_slots: u32,
        compute_units: u32,
        norm_abi: u32,
    ) -> Result<ForwardConfig> {
        let f = model.binding.directory().metadata();
        let [splits, uneven, residual, hidden, qkv, attention, gate_up, activation,
            mid, lse, partial, selected, logits, logits_f32, counters] = self.offsets.map(|offset| base + offset);
        Ok(ForwardConfig {
            down_splits: DOWN_SPLITS,
            device_cores: compute_units,
            metadata_shared: model
                .binding.directory().program_named(b"metadata")
                .map_err(|_| Error::Missing)?
                .dynamic_shared,
            epsilon_bits: f.epsilon_bits,
            attention_maximum: f.attention_maximum,
            kv_slots: u64::from(kv_slots),
            splits,
            uneven,
            residual,
            hidden,
            qkv,
            attention,
            gate_up,
            activation,
            mid,
            lse,
            partial,
            selected,
            logits,
            embedding: model.binding.tensor_named(b"model.embed_tokens.weight").map_err(|_| Error::Missing)?.address,
            rope: model.binding.tensor_named(b"rotary.cos_sin").map_err(|_| Error::Missing)?.address,
            final_norm: model.binding.tensor_named(b"model.norm.weight").map_err(|_| Error::Missing)?.address,
            head: model.binding.tensor_named(b"lm_head.weight").map_err(|_| Error::Missing)?.address,
            logits_f32,
            counters,
            layer_count: f.layers,
            hidden_size: f.hidden,
            intermediate_size: f.intermediate,
            query_heads: f.query_heads,
            kv_heads: f.kv_heads,
            head_dim: f.head_dim,
            vocab_size: f.vocab,
            norm_abi,
            ..ForwardConfig::default()
        })
    }
}
/// Select the argument ABI from the admitted original norm resource records,
/// never a model name or compiled-in model ordinal.
pub fn norm_abi(registry: Registry<'_>) -> Result<u32> {
    let bytes = |role: &[u8]| -> Result<u32> {
        let mut found = registry.entries.iter().filter(|e| e.source().role == role);
        let n = found
            .next()
            .ok_or(Error::Missing)?
            .resources()
            .parameter_bytes;
        Ok(n)
    };
    match (bytes(b"rms_norm")?, bytes(b"add_rms_norm")?) {
        (48, 32) => Ok(super::model::NORM_ABI_UPSTREAM),
        (52, 52) => Ok(super::model::NORM_ABI_FLASHINFER),
        _ => Err(Error::Unsupported),
    }
}
