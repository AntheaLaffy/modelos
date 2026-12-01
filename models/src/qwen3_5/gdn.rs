// SPDX-License-Identifier: MIT
//! SGLang fused decode convolution, packed recurrence and gated RMSNorm ABI.
//! No GPU arithmetic: these arguments select unchanged captured entries.
use modelos_core::gpu::{program::Recipe, Error, Result};
use modelos_core::memory::state::transfer::MappedRange;

/// Compile-time dimensions of the selected original Triton entries. They are
/// read from producer metadata, never inferred from a checkpoint's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Specialization {
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub conv_width: u32,
    pub state_slots: u32,
    pub conv_tile: u32,
    pub recurrent_value_tile: u32,
    pub conv_threads: u32,
    pub recurrent_threads: u32,
    pub norm_threads: u32,
    pub recurrent_shared: u32,
    pub scale_bits: u32,
    pub epsilon_bits: u32,
}

/// One launch of the Image's frame `entry` over the operands' addresses, with
/// this specialization's grid, block and shared size.
fn launch<const N: usize>(
    recipe: &Recipe<'_>,
    entry: &[u8],
    op: Op,
    args: &[i64],
    operands: &[MappedRange<'_>],
    shape: ([u32; 3], [u32; 3], u32),
) -> Result<Invocation<N, Op>> {
    let mut at = [0; 12];
    for (slot, v) in at.iter_mut().zip(operands) {
        *slot = v.address();
    }
    let l = recipe.launch(recipe.entry(entry)?, args, &at[..operands.len()])?;
    let mut data = [0; N];
    data[..l.bytes].copy_from_slice(&l.parameters[..l.bytes]);
    Ok(Invocation { op, data, used: l.bytes, grid: shape.0, block: shape.1, shared: shape.2 })
}

/// All views borrow the original owner mappings. Callers retain their leases
/// through the enclosing Step and publish state only at its completion fence.
pub struct Buffers<'a> {
    pub projected_qkvz: MappedRange<'a>,
    pub projected_ba: MappedRange<'a>,
    pub conv_state: MappedRange<'a>,
    pub initial_state: MappedRange<'a>,
    pub final_state: MappedRange<'a>,
    pub state_indices: MappedRange<'a>,
    pub conv_weight: MappedRange<'a>,
    pub a_log: MappedRange<'a>,
    pub dt_bias: MappedRange<'a>,
    pub norm_weight: MappedRange<'a>,
    pub qkv: MappedRange<'a>,
    pub z: MappedRange<'a>,
    pub b: MappedRange<'a>,
    pub a: MappedRange<'a>,
    pub value: MappedRange<'a>,
    pub normalized: MappedRange<'a>,
    pub rstd: MappedRange<'a>,
}
use super::{Invocation, Op};
/// Borrowed operands of the original SGLang convolution alone. Separating
/// this entry lets verification retain each temporal prefix before recurrence.
#[derive(Clone, Copy)]
pub struct ConvolutionBuffers<'a> {
    pub projected_qkvz: MappedRange<'a>,
    pub projected_ba: MappedRange<'a>,
    pub state: MappedRange<'a>,
    pub weight: MappedRange<'a>,
    pub indices: MappedRange<'a>,
    pub qkv: MappedRange<'a>,
    pub z: MappedRange<'a>,
    pub b: MappedRange<'a>,
    pub a: MappedRange<'a>,
}
impl Specialization {
    pub fn convolution(&self, recipe: &Recipe<'_>, rows: u32, b: ConvolutionBuffers<'_>) -> Result<Invocation<96, Op>> {
        let s = self;
        let channels = 2 * s.key_heads * s.key_dim + s.value_heads * s.value_dim;
        let operands = [b.qkv, b.z, b.b, b.a, b.projected_qkvz, b.projected_ba, b.state, b.weight, b.indices];
        launch(recipe, b"gdn_convolution", Op::Convolution, &[], &operands, ([rows, channels.div_ceil(s.conv_tile), 1], [s.conv_threads, 1, 1], 0))
    }
    /// Compose one row per admitted Request. The enclosing model owns slot
    /// selection and checks the contents of state_indices before publication.
    /// State can be in place or have distinct input/output Version banks.
    /// QKV and B scratch may be reused by the LAST norm, as in SGLang.
    pub fn decode(
        &self,
        recipe: &Recipe<'_>,
        rows: u32,
        b: &Buffers<'_>,
        mut emit: impl FnMut(Invocation<96, Op>) -> Result<()>,
    ) -> Result<()> {
        let s = self;
        let heads = rows * s.value_heads;
        let conv = s.convolution(
            recipe,
            rows,
            ConvolutionBuffers {
                projected_qkvz: b.projected_qkvz,
                projected_ba: b.projected_ba,
                state: b.conv_state,
                weight: b.conv_weight,
                indices: b.state_indices,
                qkv: b.qkv,
                z: b.z,
                b: b.b,
                a: b.a,
            },
        )?;
        let recurrent = launch(
            recipe,
            b"gdn_recurrence",
            Op::Recurrence,
            &[s.scale_bits.into()],
            &[b.qkv, b.a, b.b, b.a_log, b.dt_bias, b.value, b.initial_state, b.final_state, b.state_indices],
            ([s.value_dim.div_ceil(s.recurrent_value_tile), heads, 1], [s.recurrent_threads, 1, 1], s.recurrent_shared),
        )?;
        let norm = launch(
            recipe,
            b"gdn_norm",
            Op::GatedNorm,
            &[s.value_dim.into(), heads.into(), s.epsilon_bits.into()],
            &[b.value, b.normalized, b.norm_weight, b.z, b.rstd],
            ([heads, 1, 1], [s.norm_threads, 1, 1], 0),
        )?;
        emit(conv)?;
        emit(recurrent)?;
        emit(norm)
    }
}

/// Parameter element types of the original vLLM fused GDN MTP entry.
#[derive(Clone, Copy)]
pub enum MtpBias {
    Float32,
    Bfloat16,
    Float16,
}
impl MtpBias {
    pub fn from_word(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Float32),
            1 => Ok(Self::Bfloat16),
            2 => Ok(Self::Float16),
            _ => Err(Error::Unsupported),
        }
    }
    fn code(self) -> u32 {
        match self {
            Self::Float32 => 0,
            Self::Bfloat16 => 1,
            Self::Float16 => 2,
        }
    }
}
/// The witnessed float-state, HV/H=3, SiLU original entry. Head dimensions
/// are128; the installed original caller supports at most8 temporal columns.
/// This constructs host arguments only, not a speculative execution owner.
pub struct Mtp {
    pub key_heads: u32,
    pub value_heads: u32,
    pub state_columns: u32,
    pub bias: MtpBias,
    pub norm_bfloat16: bool,
    pub scale_bits: u32,
    pub epsilon_bits: u32,
}
#[derive(Clone, Copy)]
pub struct MtpStrides {
    pub mixed_row: u64,
    pub a_row: u64,
    pub b_row: u64,
    pub gate_row: u64,
    pub state_slot: u64,
}
pub struct MtpBuffers<'a> {
    pub mixed_qkv: MappedRange<'a>,
    pub a: MappedRange<'a>,
    pub b: MappedRange<'a>,
    pub a_log: MappedRange<'a>,
    pub dt_bias: MappedRange<'a>,
    pub state_indices: MappedRange<'a>,
    pub cu_seqlens: MappedRange<'a>,
    pub accepted: MappedRange<'a>,
    pub state: MappedRange<'a>,
    pub gate: MappedRange<'a>,
    pub norm_weight: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
impl Mtp {
    /// The owner stages monotone query offsets, valid positive state slots
    /// and an accepted count in1..=state_columns for each nonempty sequence.
    /// Original slot0 is invalid. Every temporal state and operand stays
    /// retained through the Step fence; rejected suffixes are not published.
    pub fn build(&self, recipe: &Recipe<'_>, requests: u32, s: MtpStrides, b: MtpBuffers<'_>) -> Result<Invocation<192, Op>> {
        let args = [
            self.key_heads.into(),
            self.value_heads.into(),
            self.state_columns.into(),
            self.bias.code().into(),
            self.norm_bfloat16.into(),
            self.scale_bits.into(),
            self.epsilon_bits.into(),
            s.mixed_row as i64,
            s.a_row as i64,
            s.b_row as i64,
            s.gate_row as i64,
            s.state_slot as i64,
        ];
        let operands = [
            b.mixed_qkv, b.a, b.b, b.a_log, b.dt_bias, b.state_indices, b.cu_seqlens, b.accepted, b.state, b.gate, b.norm_weight, b.output,
        ];
        launch(recipe, b"gdn_mtp", Op::Recurrence, &args, &operands, ([requests, self.value_heads, 1], [256, 1, 1], 0))
    }
}

/// One real Request in a verification window. `previous` is the number of
/// already published inputs in its prior window (1-based), or None after
/// ordinary prefill/restore. The owner stages matching convolution indices,
/// GDN temporal indices, accepted counts and query offsets from the same lease.
#[derive(Clone, Copy)]
pub struct MtpRequest {
    pub slot: u32,
    pub tokens: u32,
    pub previous: Option<u32>,
}
/// Original SG convolution plus original fused MTP GDN recurrence. The SG
/// convolution runs serially for each Request's candidate tokens; each compact
/// history is saved by an ordered copy. This retains the original SG layout
/// rather than allocating the vLLM convolution's large fixed slot strides.
/// It builds commands only: no lease, writer, queue, fence or Commit is added.
pub struct MtpVerification<'a, 'r> {
    pub convolution: Specialization,
    pub recurrence: Mtp,
    pub programs: [u32; 2],
    pub requests: &'r [MtpRequest],
    pub conv: ConvolutionBuffers<'a>,
    /// [source convolution slot, temporal column, original history cell].
    pub histories: MappedRange<'a>,
    pub recurrent_slots: u32,
    pub gdn: MtpBuffers<'a>,
}
impl MtpVerification<'_, '_> {
    /// The enclosing Program initializes fresh rows, retains all operands and
    /// publishes only the accepted prefix after completion. Histories remain
    /// keyed by the lease slot across batch reorder, never by transient row.
    /// On completion the convolution's canonical cell is its FIRST candidate
    /// prefix. The caller stages GDN column0 as its canonical recurrent cell
    /// too; accepted cached suffixes are promoted before their own Commit.
    pub fn build(
        &self,
        recipe: &Recipe<'_>,
        mut sink: impl FnMut(super::commands::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        use super::commands::{emit, Command};
        let s = &self.convolution;
        let r = &self.recurrence;
        let b = self.conv;
        let values = (s.value_heads as u64) * (128);
        let channels = ((s.key_heads as u64) * (256)) + values;
        let widths = [
            (channels + values),
            2 * s.value_heads as u64,
            channels,
            values,
            s.value_heads as u64,
            s.value_heads as u64,
        ];
        let cell = (channels) * ((s.conv_width - 1) as u64) * (2);
        let recurrence = r.build(
            recipe,
            self.requests.len() as u32,
            MtpStrides {
                mixed_row: channels,
                a_row: s.value_heads as u64,
                b_row: s.value_heads as u64,
                gate_row: values,
                state_slot: ((values) * (128)),
            },
            MtpBuffers {
                mixed_qkv: self.gdn.mixed_qkv,
                a: self.gdn.a,
                b: self.gdn.b,
                gate: self.gdn.gate,
                a_log: self.gdn.a_log,
                dt_bias: self.gdn.dt_bias,
                state_indices: self.gdn.state_indices,
                cu_seqlens: self.gdn.cu_seqlens,
                accepted: self.gdn.accepted,
                state: self.gdn.state,
                norm_weight: self.gdn.norm_weight,
                output: self.gdn.output,
            },
        )?;
        let row = |token: u32, request: usize| -> Result<Invocation<96, Op>> {
            let inputs = [b.projected_qkvz, b.projected_ba, b.qkv, b.z, b.b, b.a];
            let mut v = [b.qkv; 6];
            for (i, width) in widths.into_iter().enumerate() {
                let bytes = (width) * (2);
                v[i] = inputs[i].sub((token as u64) * (bytes), bytes)?;
            }
            s.convolution(
                recipe,
                1,
                ConvolutionBuffers {
                    projected_qkvz: v[0],
                    projected_ba: v[1],
                    state: b.state,
                    weight: b.weight,
                    indices: b.indices.sub((request as u64) * (4), 4)?,
                    qkv: v[2],
                    z: v[3],
                    b: v[4],
                    a: v[5],
                },
            )
        };
        let mut first = 0u32;
        let history = |slot: u32, column: u32| -> Result<u64> {
            Ok(self.histories.address()
                + ((slot as u64 * r.state_columns as u64 + column as u64) * (cell)))
        };
        // Restore all old selections before replacing any history bank.
        for q in self.requests {
            if let Some(n) = q.previous {
                sink(Command::Copy {
                    source: history(q.slot, n - 1)?,
                    destination: b.state.address() + q.slot as u64 * cell,
                    bytes: cell as u32,
                })?;
            }
        }
        first = 0u32;
        for (i, q) in self.requests.iter().enumerate() {
            for t in 0..q.tokens {
                emit(self.programs[0], &row(first + t, i)?, &mut sink)?;
                sink(Command::Copy {
                    source: b.state.address() + q.slot as u64 * cell,
                    destination: history(q.slot, t)?,
                    bytes: cell as u32,
                })?;
            }
            first += q.tokens;
        }
        // A verification Step first publishes just one consumed input. Keep
        // its convolution history canonical even when later candidates were
        // computed. Cached accepted outputs promote their own saved history
        // before their later publication; discarding a CPU cache is harmless.
        for q in self.requests {
            sink(Command::Copy {
                source: history(q.slot, 0)?,
                destination: b.state.address() + q.slot as u64 * cell,
                bytes: cell as u32,
            })?;
        }
        emit(self.programs[1], &recurrence, &mut sink)
    }
}
