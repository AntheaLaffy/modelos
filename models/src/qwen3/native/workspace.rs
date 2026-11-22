// SPDX-License-Identifier: MIT
//! Image-sized native inference scratch and live forward arguments.
//! No allocation, transport, captured addresses, Work creation or execution.
use super::{
    attention::MAX_KV_SPLITS,
    model::{Forward, ForwardConfig, Layer},
    Error, Result,
};
/// The original forward permits up to eight split-K down-projection partials.
/// This is the retained library recipe bound, not the Image attention split cap.
pub const DOWN_SPLITS: u32 = 8;
use crate::qwen3::Model;
use modelos_core::{image::modules::Registry, Work};

/// Offsets within one owner-held scratch Mapping. Attention's compiled stride
/// is eight even when the Image's numerical split maximum is smaller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceLayout {
    pub bytes: u64,
    pub rows: u32,
    pub outputs: u32,
    splits: u64,
    uneven: u64,
    residual: u64,
    hidden: u64,
    qkv: u64,
    attention: u64,
    gate_up: u64,
    activation: u64,
    mid: u64,
    lse: u64,
    partial: u64,
    selected: u64,
    logits: u64,
    logits_f32: u64,
    counters: u64,
}
fn take(at: &mut u64, count: u64, width: u64) -> Result<u64> {
    let start = at.checked_add(255).map(|n| n & !255).ok_or(Error::Bounds)?;
    *at = count
        .checked_mul(width)
        .and_then(|n| start.checked_add(n))
        .ok_or(Error::Bounds)?;
    Ok(start)
}
impl WorkspaceLayout {
    /// Size the admitted Image envelope, without reserving any Request or KV.
    pub fn for_model(model: &Model<'_>) -> Result<Self> {
        let f = model.facts();
        if f.family != 0 || f.rows == 0 || f.batch == 0 {
            return Err(Error::Invalid);
        }
        let (r, b, h) = (u64::from(f.rows), u64::from(f.batch), u64::from(f.hidden));
        let query = u64::from(f.query_heads)
            .checked_mul(u64::from(f.head_dim))
            .ok_or(Error::Bounds)?;
        let kv = u64::from(f.kv_heads)
            .checked_mul(u64::from(f.head_dim))
            .ok_or(Error::Bounds)?;
        let packed = query
            .checked_add(kv.checked_mul(2).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        let intermediate = u64::from(f.intermediate);
        let vocab = u64::from(f.vocab);
        let partial_rows = r.checked_mul(intermediate).ok_or(Error::Bounds)?;
        let down_partials = r
            .checked_mul(h)
            .and_then(|n| n.checked_mul(u64::from(DOWN_SPLITS)))
            .ok_or(Error::Bounds)?;
        let partial_outputs = b.checked_mul(vocab).ok_or(Error::Bounds)?;
        let mut at = 0;
        let splits = take(&mut at, b, 4)?;
        let uneven = take(&mut at, b, 4)?;
        let residual = take(&mut at, r, h * 2)?;
        let hidden = take(&mut at, r, h * 2)?;
        let qkv = take(&mut at, r, packed.checked_mul(2).ok_or(Error::Bounds)?)?;
        let attention = take(&mut at, r, query.checked_mul(2).ok_or(Error::Bounds)?)?;
        let gate_up = take(&mut at, r, intermediate * 4)?;
        let activation = take(&mut at, r, intermediate * 2)?;
        // Only decode rows consume partial attention, one per Request. Keep
        // the original kernel's full compiled eight-partition row stride.
        let mid = take(&mut at, b, query * u64::from(MAX_KV_SPLITS) * 4)?;
        let lse = take(
            &mut at,
            b,
            u64::from(f.query_heads) * u64::from(MAX_KV_SPLITS) * 4,
        )?;
        let partial = take(
            &mut at,
            partial_rows.max(down_partials).max(partial_outputs),
            4,
        )?;
        let selected = take(&mut at, b, h * 2)?;
        let logits = take(&mut at, b, vocab * 2)?;
        let logits_f32 = take(&mut at, b, vocab * 4)?;
        let counters = take(&mut at, b, 8)?;
        let bytes = at.checked_add(255).map(|n| n & !255).ok_or(Error::Bounds)?;
        Ok(Self {
            bytes,
            rows: f.rows,
            outputs: f.batch,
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
            logits_f32,
            counters,
        })
    }
    /// Construct arguments for actual normalized Work. NativeInputs later
    /// writes ids/positions/causal indices from real prompt/Version ownership.
    /// `compute_units` is the actual device count; original recipes use it. CPU
    /// command fixtures may explicitly supply simulated geometry.
    #[allow(clippy::too_many_arguments)]
    pub fn forward<'a>(
        &self,
        model: &Model<'_>,
        layers: &'a [Layer],
        work: &[Work],
        base: u64,
        tokens: u64,
        phase: u32,
        leading: u32,
        kv_slots: u32,
        compute_units: u32,
        norm_abi: u32,
        last: &mut [u32],
    ) -> Result<Forward<'a>> {
        let f = model.facts();
        if *self != Self::for_model(model)?
            || layers.len() != f.layers as usize
            || work.is_empty()
            || work.len() > self.outputs as usize
            || last.len() != work.len()
            || phase > 1
            || compute_units == 0
            || kv_slots == 0
            || kv_slots > f.kv_slots
            || base == 0
            || base & 255 != 0
            || base.checked_add(self.bytes).is_none_or(|n| n > 1 << 57)
            || tokens == 0
            || tokens & 7 != 0
        {
            return Err(Error::Invalid);
        }
        let mut rows = 0u32;
        for (i, w) in work.iter().enumerate() {
            if w.count == 0 || (phase == 1 || i < (leading as usize)) && w.count != 1 {
                return Err(Error::Invalid);
            }
            rows = rows.checked_add(w.count).ok_or(Error::Bounds)?;
            last[i] = rows - 1;
        }
        if rows > self.rows
            || phase == 0 && leading as usize >= work.len()
            || phase == 1 && leading != 0
        {
            return Err(Error::Invalid);
        }
        let maximum = if phase == 0 {
            work[leading as usize..]
                .iter()
                .map(|w| w.count)
                .max()
                .unwrap()
        } else {
            1
        };
        Ok(Forward {
            layers,
            config: ForwardConfig {
                rows,
                outputs: work.len() as u32,
                down_splits: DOWN_SPLITS,
                device_cores: compute_units,
                max_sequences: f.rows,
                metadata_shared: model
                    .program(b"metadata")
                    .map_err(|_| Error::Missing)?
                    .dynamic_shared,
                epsilon_bits: f.epsilon_bits,
                attention_maximum: f.attention_maximum,
                phase,
                max_extend: maximum,
                kv_slots: u64::from(kv_slots),
                ids: 0,
                positions: 0,
                slots: 0,
                lengths: 0,
                indptr: 0,
                indices: 0,
                splits: base + self.splits,
                uneven: base + self.uneven,
                residual: base + self.residual,
                hidden: base + self.hidden,
                qkv: base + self.qkv,
                attention: base + self.attention,
                gate_up: base + self.gate_up,
                activation: base + self.activation,
                mid: base + self.mid,
                lse: base + self.lse,
                partial: base + self.partial,
                // Head consumes these exact rows after final norm. A
                // contiguous selection is already a view, including every
                // decode batch and the single-request prefill tail.
                selected: if last.windows(2).all(|rows| rows[1] == rows[0] + 1) {
                    base + self.hidden + u64::from(last[0]) * u64::from(f.hidden) * 2
                } else {
                    base + self.selected
                },
                logits: base + self.logits,
                tokens,
                embedding: model.embedding().map_err(|_| Error::Missing)?.address,
                rope: model.rotary().map_err(|_| Error::Missing)?.address,
                final_norm: model.final_norm().map_err(|_| Error::Missing)?.address,
                head: model.head().map_err(|_| Error::Missing)?.address,
                logits_f32: base + self.logits_f32,
                counters: base + self.counters,
                counter_zero: 0,
                qo: 0,
                layer_count: f.layers,
                hidden_size: f.hidden,
                intermediate_size: f.intermediate,
                query_heads: f.query_heads,
                kv_heads: f.kv_heads,
                head_dim: f.head_dim,
                vocab_size: f.vocab,
                decode_rows: leading,
                norm_abi,
            },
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
        if found.next().is_some() {
            return Err(Error::Invalid);
        }
        Ok(n)
    };
    match (bytes(b"rms_norm")?, bytes(b"add_rms_norm")?) {
        (48, 32) => Ok(super::helpers::NORM_ABI_UPSTREAM),
        (52, 52) => Ok(super::helpers::NORM_ABI_FLASHINFER),
        _ => Err(Error::Unsupported),
    }
}
