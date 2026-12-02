// SPDX-License-Identifier: MIT
//! SGLang fused decode convolution, packed recurrence and gated RMSNorm ABI.
//! No GPU arithmetic: these arguments select unchanged captured entries.
use modelos_core::gpu::program::Step;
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
        super::gate::frame(recipe, b"gdn_convolution", Op::Convolution, &[], &operands, ([rows, channels.div_ceil(s.conv_tile), 1], [s.conv_threads, 1, 1], 0))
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
        let recurrent = super::gate::frame(
            recipe,
            b"gdn_recurrence",
            Op::Recurrence,
            &[s.scale_bits.into()],
            &[b.qkv, b.a, b.b, b.a_log, b.dt_bias, b.value, b.initial_state, b.final_state, b.state_indices],
            ([s.value_dim.div_ceil(s.recurrent_value_tile), heads, 1], [s.recurrent_threads, 1, 1], s.recurrent_shared),
        )?;
        let norm = super::gate::frame(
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
        super::gate::frame(recipe, b"gdn_mtp", Op::Recurrence, &args, &operands, ([requests, self.value_heads, 1], [256, 1, 1], 0))
    }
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
    pub requests: &'r [super::forward::Request],
    pub conv: ConvolutionBuffers<'a>,
    /// [source convolution slot, temporal column, original history cell].
    pub histories: MappedRange<'a>,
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
        mut sink: impl FnMut(modelos_core::gpu::program::Step<'_, (u32, super::Op)>) -> Result<()>,
    ) -> Result<()> {
        let s = &self.convolution;
        let r = &self.recurrence;
        let b = self.conv;
        let g = &self.gdn;
        let pointers = [
            (b"projected_qkvz" as &[u8], b.projected_qkvz), (b"projected_ba", b.projected_ba),
            (b"conv_state", b.state), (b"conv_weight", b.weight), (b"indices", b.indices),
            (b"conv.qkv", b.qkv), (b"conv.z", b.z), (b"conv.b", b.b), (b"conv.a", b.a),
            (b"histories", self.histories), (b"qkv", g.mixed_qkv), (b"a", g.a), (b"b", g.b),
            (b"a_log", g.a_log), (b"dt_bias", g.dt_bias), (b"state_indices", g.state_indices),
            (b"cu_seqlens", g.cu_seqlens), (b"accepted", g.accepted), (b"recurrent_state", g.state),
            (b"z", g.gate), (b"norm_weight", g.norm_weight), (b"normalized", g.output),
        ];
        let mut run = |name: &[u8], request: usize, q: &super::forward::Request, token: u32, column: u32| {
            let input = |name: &[u8]| -> Result<i64> {
                if let Some((_,v)) = pointers.iter().find(|(n,_)| *n == name) { return Ok(v.address() as i64); }
                Ok(match name {
                    b"key_heads" => s.key_heads.into(), b"value_heads" => s.value_heads.into(),
                    b"conv_width" => s.conv_width.into(), b"state_columns" => r.state_columns.into(),
                    b"slot" => q.slot.into(), b"previous" => q.previous.into(), b"column" => column.into(),
                    b"token" => token.into(), b"request" => request as i64, b"requests" => self.requests.len() as i64,
                    b"conv_tile" => s.conv_tile.into(), b"conv_threads" => s.conv_threads.into(),
                    b"bias" => r.bias.code().into(), b"norm_bfloat16" => r.norm_bfloat16.into(),
                    b"scale_bits" => r.scale_bits.into(), b"epsilon_bits" => r.epsilon_bits.into(),
                    _ => return Err(modelos_core::gpu::Error::Invalid),
                })
            };
            recipe.stage(name, 0, input, &[], &mut |step| match step {
                modelos_core::gpu::program::Step::Copy { source, destination, bytes } => sink(Step::Copy { source, destination, bytes }),
                Step::Kernel { role, parameters, grid, block, shared } => {
                    let (program,op) = if role == b"conv" { (self.programs[0],Op::Convolution) } else { (self.programs[1],Op::Recurrence) };
                    sink(Step::Kernel { role: (program, op), parameters, grid, block, shared })
                }
            })
        };
        // Restore every prior selection before replacing any history bank.
        for (i, q) in self.requests.iter().enumerate() {
            run(b"gdn_verify_begin", i, q, 0, 0)?;
        }
        let mut token = 0;
        for (i, q) in self.requests.iter().enumerate() {
            for column in 0..q.tokens {
                run(b"gdn_verify_row", i, q, token + column, column)?;
            }
            token += q.tokens;
        }
        for (i,q) in self.requests.iter().enumerate() { run(b"gdn_verify_end",i,q,0,0)?; }
        let empty = super::forward::Request { slot: 0, tokens: 0, previous: 0 };
        run(b"gdn_verify_finish",0,self.requests.first().unwrap_or(&empty),0,0)
    }
}
