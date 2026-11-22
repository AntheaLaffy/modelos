// SPDX-License-Identifier: MIT
//! Original SGLang parallel GDN prefill entries, with fresh native arguments.
//! These leaf recipes own no queue, table, state lease or runtime. The same
//! model owner must materialize dense Q/K/V and retain real varlen tables.
use super::{Invocation, Op};
use modelos_core::gpu::{Error, Result};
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
    if chunk == 0 {
        return Err(Error::Invalid);
    }
    let end = position.checked_add(maximum).ok_or(Error::Bounds)?;
    let boundary = end / chunk * chunk;
    Ok(boundary.checked_sub(position).filter(|&tokens| tokens != 0))
}
fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or(Error::Bounds)
}
fn scalar(n: u64) -> Result<u32> {
    if n > i32::MAX as u64 {
        return Err(Error::Bounds);
    }
    Ok(n as u32)
}
fn span(rows: u64, stride: u64, width: u64) -> Result<u64> {
    if rows == 0 || stride < width {
        return Err(Error::Bounds);
    }
    mul(rows - 1, stride)?
        .checked_add(width)
        .ok_or(Error::Bounds)
}
fn ceil(n: u32, d: u32) -> Result<u32> {
    if d == 0 {
        return Err(Error::Invalid);
    }
    Ok(n.div_ceil(d))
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
        stage: Stage,
        shape: Shape,
        views: &[MappedRange<'_>],
    ) -> Result<Invocation<128>> {
        let s = self;
        let t = shape.tokens as u64;
        let b = shape.sequences as u64;
        let chunks = shape.chunks as u64;
        if [
            s.key_heads,
            s.value_heads,
            s.key_dim,
            s.value_dim,
            s.conv_width,
            s.state_slots,
            s.conv_tokens,
            s.conv_features,
            s.gating_heads,
            s.l2_rows,
            s.chunk,
            s.norm_rows,
            shape.tokens,
            shape.sequences,
            shape.chunks,
            shape.maximum,
        ]
        .contains(&0)
            || s.value_heads % s.key_heads != 0
            || s.conv_width < 2
            || shape.sequences > s.state_slots
            || shape.sequences > shape.tokens
            || shape.maximum > shape.tokens
            || shape.chunks < shape.sequences
            || shape.chunks > shape.tokens
            || shape.chunks < ceil(shape.maximum, s.chunk)?
            || shape.tokens > i32::MAX as u32
            || !f32::from_bits(s.epsilon_bits).is_finite()
            || f32::from_bits(s.epsilon_bits) <= 0.0
            || !f32::from_bits(s.scale_bits).is_finite()
            || f32::from_bits(s.scale_bits) <= 0.0
        {
            return Err(Error::Invalid);
        }
        let (kh, vh, kd, vd) = (
            s.key_heads as u64,
            s.value_heads as u64,
            s.key_dim as u64,
            s.value_dim as u64,
        );
        let keys = mul(kh, kd)?;
        let values = mul(vh, vd)?;
        let channels = mul(keys, 2)?.checked_add(values).ok_or(Error::Bounds)?;
        let packed = channels.checked_add(values).ok_or(Error::Bounds)?;
        let key_rows = scalar(mul(t, kh)?)?;
        let value_rows = scalar(mul(t, vh)?)?;
        let gate_stride = scalar(mul(vh, 2)?)?;
        let state_stride = scalar(mul(mul(vh, vd)?, kd)?)?;
        let packed_stride = scalar(packed)?;
        let key = mul(mul(t, keys)?, 2)?;
        let value = mul(mul(t, values)?, 2)?;
        let gate = mul(mul(t, vh)?, 4)?;
        let matrix = mul(mul(mul(t, vh)?, s.chunk as u64)?, 2)?;
        let w = mul(mul(mul(t, vh)?, kd)?, 2)?;
        let h = mul(mul(mul(mul(chunks, vh)?, vd)?, kd)?, 2)?;
        let state = mul(mul(mul(mul(s.state_slots as u64, vh)?, vd)?, kd)?, 4)?;
        let indptr = mul(b + 1, 4)?;
        let indices = mul(b, 4)?;
        let chunk_indices = mul(chunks, 8)?;
        let resource = s.resources[stage as usize];
        if resource.threads == 0 || resource.threads > 1024 || resource.threads % 32 != 0 {
            return Err(Error::Invalid);
        }
        let (op, grid, bytes, sizes, alignments): (_, _, _, &[u64], &[u64]) = match stage {
            Stage::Convolution => (
                Op::PrefillConvolution,
                [
                    shape.sequences,
                    ceil(shape.maximum, s.conv_tokens)?,
                    ceil(
                        u32::try_from(channels).map_err(|_| Error::Bounds)?,
                        s.conv_features,
                    )?,
                ],
                80,
                &[
                    mul(span(t, packed, channels)?, 2)?,
                    mul(mul(channels, s.conv_width as u64)?, 2)?,
                    mul(
                        mul(
                            mul(s.state_slots as u64, channels)?,
                            s.conv_width as u64 - 1,
                        )?,
                        2,
                    )?,
                    indices,
                    b,
                    indptr,
                    mul(mul(t, channels)?, 2)?,
                ],
                &[2, 2, 2, 4, 1, 4, 2],
            ),
            Stage::Gating => (
                Op::PrefillGating,
                [shape.tokens, 1, ceil(s.value_heads, s.gating_heads)?],
                72,
                &[
                    gate,
                    gate,
                    mul(vh, 4)?,
                    mul(span(t, mul(vh, 2)?, vh)?, 2)?,
                    mul(span(t, mul(vh, 2)?, vh)?, 2)?,
                    mul(vh, 2)?,
                ],
                &[4, 4, 4, 2, 2, 2],
            ),
            Stage::L2 => (
                Op::PrefillL2,
                [ceil(key_rows, s.l2_rows)?, 1, 1],
                40,
                &[key, key],
                &[2, 2],
            ),
            Stage::Cumsum => (
                Op::PrefillCumsum,
                [shape.chunks, s.value_heads, 1],
                56,
                &[gate, gate, indptr, chunk_indices],
                &[4, 4, 4, 4],
            ),
            Stage::Kkt => (
                Op::PrefillKkt,
                [shape.chunks, s.value_heads, 1],
                72,
                &[key, gate, gate, matrix, indptr, chunk_indices],
                &[2, 4, 4, 2, 4, 4],
            ),
            Stage::Recompute => (
                Op::PrefillRecompute,
                [shape.chunks, s.value_heads, 1],
                96,
                &[
                    key,
                    value,
                    gate,
                    w,
                    value,
                    matrix,
                    gate,
                    indptr,
                    chunk_indices,
                ],
                &[2, 2, 4, 2, 2, 2, 4, 4, 4],
            ),
            Stage::State => (
                Op::PrefillState,
                [
                    ceil(s.value_dim, 32)?,
                    shape
                        .sequences
                        .checked_mul(s.value_heads)
                        .ok_or(Error::Bounds)?,
                    1,
                ],
                112,
                &[
                    key,
                    value,
                    w,
                    value,
                    gate,
                    h,
                    state,
                    indices,
                    indptr,
                    mul(b + 1, 8)?,
                ],
                &[2, 2, 2, 2, 4, 2, 4, 4, 4, 8],
            ),
            Stage::Output => (
                Op::PrefillOutput,
                [ceil(s.value_dim, 64)?, shape.chunks, s.value_heads],
                88,
                &[key, key, value, h, gate, value, indptr, chunk_indices],
                &[2, 2, 2, 2, 4, 2, 4, 4],
            ),
            Stage::Norm => (
                Op::PrefillNorm,
                [ceil(value_rows, s.norm_rows)?, 1, 1],
                88,
                &[
                    value,
                    value,
                    mul(vd, 2)?,
                    mul(span(t, packed, values)?, 2)?,
                    gate,
                ],
                &[2, 2, 2, 2, 4],
            ),
        };
        if views.len() != sizes.len() {
            return Err(Error::Arguments);
        }
        for ((v, n), alignment) in views.iter().zip(sizes).zip(alignments) {
            if v.bytes() < *n || v.address() % alignment != 0 {
                return Err(Error::Bounds);
            }
        }
        let mut call = Invocation {
            op,
            grid,
            block: [resource.threads, 1, 1],
            shared: resource.shared,
            data: [0; 128],
            used: bytes,
        };
        for (i, v) in views.iter().enumerate() {
            let offset = if stage == Stage::State && i >= 8 {
                72 + (i - 8) * 8
            } else {
                i * 8
            };
            call.wide(offset, v.address());
        }
        match stage {
            Stage::Convolution => call.word(56, shape.tokens),
            Stage::Gating => {
                call.word(48, gate_stride);
                call.word(52, gate_stride);
            }
            Stage::L2 => {
                call.word(16, s.epsilon_bits);
                call.word(20, key_rows);
            }
            Stage::Cumsum => call.word(32, shape.tokens),
            Stage::Kkt => call.word(48, shape.tokens),
            Stage::Recompute => call.word(72, shape.tokens),
            Stage::State => {
                call.word(64, state_stride);
                call.word(88, 0);
                call.word(92, shape.tokens);
            }
            Stage::Output => {
                call.word(64, s.scale_bits);
                call.word(68, shape.tokens);
            }
            Stage::Norm => {
                call.word(40, s.value_dim);
                call.word(44, s.value_dim);
                call.word(48, 0);
                call.word(52, packed_stride);
                call.word(56, s.value_dim);
                call.word(60, value_rows);
                call.word(64, s.epsilon_bits);
            }
        }
        Ok(call)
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
        assert_eq!(preferred_prefix_tokens(0, 1, 0), Err(Error::Invalid));
    }
}
