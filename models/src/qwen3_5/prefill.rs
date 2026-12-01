// SPDX-License-Identifier: MIT
//! Original SGLang parallel GDN prefill entries, with fresh native arguments.
//! These leaf recipes own no queue, table, state lease or runtime. The same
//! model owner must materialize dense Q/K/V and retain real varlen tables.
use super::{Invocation, Op};
use modelos_core::gpu::{program::Recipe, Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Stage {
    Convolution,
    Gating,
    L2,
    Cumsum,
    Kkt,
    Recompute,
    State,
    Output,
    Norm,
}
pub const STAGES: [Stage; 9] = [
    Stage::Convolution,
    Stage::Gating,
    Stage::L2,
    Stage::Cumsum,
    Stage::Kkt,
    Stage::Recompute,
    Stage::State,
    Stage::Output,
    Stage::Norm,
];
#[derive(Clone, Copy, Debug)]
pub struct Resources {
    pub threads: u32,
    pub shared: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub tokens: u32,
    pub sequences: u32,
    pub chunks: u32,
    pub maximum: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct Specialization {
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub conv_width: u32,
    pub state_slots: u32,
    pub conv_tokens: u32,
    pub conv_features: u32,
    pub gating_heads: u32,
    pub l2_rows: u32,
    pub chunk: u32,
    pub norm_rows: u32,
    pub epsilon_bits: u32,
    pub scale_bits: u32,
    pub resources: [Resources; 9],
}
/// Prefer a complete original GDN chunk when introducing a cache split.
/// This changes neither the state codec nor which old Snapshots can restore.
/// Keeping the original chunk arithmetic avoids an artificial split inside
/// its BF16 intermediate solve and FP32 recurrent update.
pub fn preferred_prefix_tokens(position: u32, maximum: u32, chunk: u32) -> Result<Option<u32>> {
    let end = position.checked_add(maximum).ok_or(Error::Bounds)?;
    let boundary = end / chunk * chunk;
    Ok(boundary.checked_sub(position).filter(|&tokens| tokens != 0))
}

impl Specialization {
    /// Active operand order follows each original source signature. The source
    /// observer/test names these roles explicitly; constexpr/None arguments and
    /// both null Triton scratch operands create no dummy Mapping.
    ///
    /// Convolution: packed,weight,state,indices,has_initial,indptr,convolved.
    /// Gating: g,beta,A_log,a,b,dt_bias. L2: dense_input,dense_output.
    /// Cumsum: g,cumulative_g,indptr,chunk_indices.
    /// Kkt: k,cumulative_g,beta,A,indptr,chunk_indices.
    /// Recompute: k,v,beta,w,u,A,cumulative_g,indptr,chunk_indices.
    /// State: k,u,w,v_new,cumulative_g,h,state,indices,indptr,chunk_offsets.
    /// Output: q,k,v_new,h,cumulative_g,output,indptr,chunk_indices.
    /// Norm: output,normalized,weight,z,rstd.
    pub fn build(
        &self,
        recipe: &Recipe<'_>,
        stage: Stage,
        shape: Shape,
        views: &[MappedRange<'_>],
    ) -> Result<Invocation<128, Op>> {
        let s = self;
        let (kh, vh, kd, vd) = (s.key_heads, s.value_heads, s.key_dim, s.value_dim);
        let channels = 2 * kh * kd + vh * vd;
        let packed = channels + vh * vd;
        let (tokens, key_rows, value_rows) = (i64::from(shape.tokens), i64::from(shape.tokens * kh), i64::from(shape.tokens * vh));
        let (op, name, grid, args): (_, &[u8], _, &[i64]) = match stage {
            Stage::Convolution => (
                Op::PrefillConvolution,
                b"prefill_convolution",
                [shape.sequences, shape.maximum.div_ceil(s.conv_tokens), channels.div_ceil(s.conv_features)],
                &[tokens],
            ),
            Stage::Gating => (
                Op::PrefillGating,
                b"prefill_gating",
                [shape.tokens, 1, vh.div_ceil(s.gating_heads)],
                &[i64::from(vh * 2)],
            ),
            Stage::L2 => (
                Op::PrefillL2,
                b"prefill_l2",
                [(key_rows as u32).div_ceil(s.l2_rows), 1, 1],
                &[s.epsilon_bits.into(), key_rows],
            ),
            Stage::Cumsum => (Op::PrefillCumsum, b"prefill_cumsum", [shape.chunks, vh, 1], &[tokens]),
            Stage::Kkt => (Op::PrefillKkt, b"prefill_kkt", [shape.chunks, vh, 1], &[tokens]),
            Stage::Recompute => (Op::PrefillRecompute, b"prefill_recompute", [shape.chunks, vh, 1], &[tokens]),
            Stage::State => (
                Op::PrefillState,
                b"prefill_state",
                [vd.div_ceil(32), shape.sequences * vh, 1],
                &[i64::from(vh * vd * kd), tokens],
            ),
            Stage::Output => (
                Op::PrefillOutput,
                b"prefill_output",
                [vd.div_ceil(64), shape.chunks, vh],
                &[s.scale_bits.into(), tokens],
            ),
            Stage::Norm => (
                Op::PrefillNorm,
                b"prefill_norm",
                [(value_rows as u32).div_ceil(s.norm_rows), 1, 1],
                &[vd.into(), packed.into(), value_rows, s.epsilon_bits.into()],
            ),
        };
        let resource = s.resources[stage as usize];
        let mut at = [0; 10];
        for (slot, v) in at.iter_mut().zip(views) {
            *slot = v.address();
        }
        let l = recipe.launch(recipe.entry(name)?, args, &at[..views.len()])?;
        let mut data = [0; 128];
        data[..l.bytes].copy_from_slice(&l.parameters[..l.bytes]);
        Ok(Invocation { op, data, used: l.bytes, grid, block: [resource.threads, 1, 1], shared: resource.shared })
    }
}

#[cfg(test)]
mod preferred_prefix_tests {
    use super::*;
    #[test]
    fn prefer_original_absolute_chunks_and_leave_short_remainders_unsplit() {
        for (position, maximum, chunk, expected) in [
            (0, 124, 64, Some(64)),
            (64, 60, 64, None),
            (0, 63, 64, None),
            (0, 127, 64, Some(64)),
            (1, 124, 64, Some(63)),
            (0, 2047, 64, Some(1984)),
            (0, 47, 16, Some(32)),
        ] {
            assert_eq!(
                preferred_prefix_tokens(position, maximum, chunk),
                Ok(expected)
            );
        }
        assert_eq!(preferred_prefix_tokens(u32::MAX, 1, 64), Err(Error::Bounds));
    }
}
