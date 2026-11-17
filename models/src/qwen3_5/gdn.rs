// SPDX-License-Identifier: MIT
//! SGLang fused decode convolution, packed recurrence and gated RMSNorm ABI.
//! No GPU arithmetic: these arguments select unchanged captured entries.
use modelos_core::gpu::{
    checkpoint::MappedRange,
    program::{KernelBinding, Sequence},
    Error, Result,
};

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
fn product(parts: &[u64]) -> Result<u64> {
    parts.iter().try_fold(1u64, |n, &v| n.checked_mul(v).ok_or(Error::Bounds))
}
fn word(value: u64) -> Result<u32> { u32::try_from(value).map_err(|_| Error::Bounds) }
fn ceil(n: u32, tile: u32) -> Result<u32> {
    if tile == 0 { return Err(Error::Invalid); }
    Ok(n / tile + u32::from(n % tile != 0))
}
fn view(range: MappedRange<'_>, bytes: u64, alignment: u64) -> Result<u64> {
    if bytes == 0 || bytes > range.bytes() || range.address() % alignment != 0 {
        return Err(Error::Bounds);
    }
    Ok(range.address())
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op { Convolution, Recurrence, GatedNorm }
/// Exact by-value ABI payload, including Triton's two null scratch arguments.
/// It contains no captured address or CUDA context; views provide every VA.
pub struct Invocation {
    pub op: Op,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    data: [u8; 96],
    used: usize,
}
impl Invocation {
    pub fn parameters(&self) -> &[u8] { &self.data[..self.used] }
    fn wide(&mut self, at: usize, value: u64) { self.data[at..at+8].copy_from_slice(&value.to_le_bytes()); }
    fn word(&mut self, at: usize, value: u32) { self.data[at..at+4].copy_from_slice(&value.to_le_bytes()); }
    /// The Image's role binding supplies this Op's original entry. The common
    /// recorder validates its admitted resources and retains the command DAG.
    pub fn record(&self, entry: &KernelBinding<'_>, sequence: &mut Sequence<'_>) -> Result<()> {
        if entry.resources().parameter_bytes as usize != self.used { return Err(Error::Arguments); }
        sequence.kernel(&entry.resources(), entry.template(), self.parameters(), self.grid, self.block, self.shared)
    }
}
impl Specialization {
    /// Compose one row per admitted Request. The enclosing model owns slot
    /// selection and checks the contents of state_indices before publication.
    /// State can be in place or have distinct input/output Version banks.
    /// QKV and B scratch may be reused by the LAST norm, as in SGLang.
    pub fn decode(&self, rows: u32, b: &Buffers<'_>, mut emit: impl FnMut(Invocation) -> Result<()>) -> Result<()> {
        let s = self;
        if rows == 0 || rows > s.state_slots || s.key_heads == 0 || s.value_heads == 0
            || s.value_heads % s.key_heads != 0 || s.key_dim == 0 || s.value_dim == 0
            || s.conv_width < 2 || s.conv_tile == 0 || s.recurrent_value_tile == 0
            || [s.conv_threads,s.recurrent_threads,s.norm_threads].iter().any(|&v| v == 0 || v > 1024)
            || !f32::from_bits(s.scale_bits).is_finite() || f32::from_bits(s.scale_bits) <= 0.0
            || !f32::from_bits(s.epsilon_bits).is_finite() || f32::from_bits(s.epsilon_bits) <= 0.0
        { return Err(Error::Invalid); }
        let v = product(&[s.value_heads as u64, s.value_dim as u64])?;
        let qk = product(&[2, s.key_heads as u64, s.key_dim as u64])?;
        let channels = qk.checked_add(v).ok_or(Error::Bounds)?;
        let qkvz = channels.checked_add(v).ok_or(Error::Bounds)?;
        let bf = |n| product(&[rows as u64, n, 2]);
        let conv = product(&[s.state_slots as u64, channels, (s.conv_width-1) as u64, 2])?;
        let state = product(&[s.state_slots as u64, s.value_heads as u64, s.key_dim as u64, s.value_dim as u64, 4])?;
        // Validate all views before appending any work to a caller's recorder.
        let qkvz = view(b.projected_qkvz,bf(qkvz)?,2)?;
        let ba = view(b.projected_ba,bf(2*s.value_heads as u64)?,2)?;
        let cs = view(b.conv_state,conv,2)?;
        let h0 = view(b.initial_state,state,4)?;
        let ht = view(b.final_state,state,4)?;
        let indices = view(b.state_indices,product(&[rows as u64,4])?,4)?;
        let cw = view(b.conv_weight,product(&[channels,s.conv_width as u64,2])?,2)?;
        let a_log = view(b.a_log,product(&[s.value_heads as u64,4])?,4)?;
        let dt = view(b.dt_bias,product(&[s.value_heads as u64,2])?,2)?;
        let nw = view(b.norm_weight,product(&[s.value_dim as u64,2])?,2)?;
        let qkv = view(b.qkv,bf(channels)?,2)?;
        let z = view(b.z,bf(v)?,2)?;
        let beta = view(b.b,bf(s.value_heads as u64)?,2)?;
        let alpha = view(b.a,bf(s.value_heads as u64)?,2)?;
        let value = view(b.value,bf(v)?,2)?;
        let normalized = view(b.normalized,bf(v)?,2)?;
        let rstd = view(b.rstd,product(&[rows as u64,s.value_heads as u64,4])?,4)?;
        let heads = word(product(&[rows as u64,s.value_heads as u64])?)?;
        if heads > i32::MAX as u32 || s.value_dim > i32::MAX as u32 { return Err(Error::Bounds); }
        let mut conv = Invocation {op:Op::Convolution,data:[0;96],used:88,
            grid:[rows,ceil(word(channels)?,s.conv_tile)?,1],block:[s.conv_threads,1,1],shared:0};
        for (i,p) in [qkv,z,beta,alpha,qkvz,ba,cs,cw,indices].into_iter().enumerate() { conv.wide(i*8,p); }
        let mut recurrent = Invocation {op:Op::Recurrence,data:[0;96],used:96,
            grid:[ceil(s.value_dim,s.recurrent_value_tile)?,heads,1],block:[s.recurrent_threads,1,1],shared:s.recurrent_shared};
        for (i,p) in [qkv,alpha,beta,a_log,dt,value,h0,ht,indices].into_iter().enumerate() { recurrent.wide(i*8,p); }
        recurrent.word(72,s.scale_bits);
        let mut norm = Invocation {op:Op::GatedNorm,data:[0;96],used:88,
            grid:[heads,1,1],block:[s.norm_threads,1,1],shared:0};
        for (i,p) in [value,normalized,nw,z,rstd].into_iter().enumerate() { norm.wide(i*8,p); }
        for at in [40,44,48] { norm.word(at,s.value_dim); }
        norm.word(60,heads);
        norm.word(64,s.epsilon_bits);
        emit(conv)?;
        emit(recurrent)?;
        emit(norm)
    }
}
