// SPDX-License-Identifier: MIT
//! SGLang fused decode convolution, packed recurrence and gated RMSNorm ABI.
//! No GPU arithmetic: these arguments select unchanged captured entries.
use modelos_core::gpu::{program::{Recipe, Step}, Error, Result};
use modelos_core::memory::state::transfer::MappedRange;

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
}
/// The witnessed float-state, HV/H=3, SiLU original entry. Head dimensions
/// are128; the installed original caller supports at most8 temporal columns.
/// The Image producer reads this geometry when publishing verification stages.
pub struct Mtp {
    pub key_heads: u32,
    pub value_heads: u32,
    pub state_columns: u32,
    pub bias: MtpBias,
    pub norm_bfloat16: bool,
    pub scale_bits: u32,
    pub epsilon_bits: u32,
}
/// Original SG convolution plus original fused MTP GDN recurrence. The SG
/// convolution runs serially for each Request's candidate tokens; each compact
/// history is saved by an ordered copy. This retains the original SG layout
/// rather than allocating the vLLM convolution's large fixed slot strides.
/// The owner retains pointers and COPY operands through the enclosing Program fence.
pub fn verify(
    recipe: &Recipe<'_>,
    requests: &[super::forward::Request],
    copies: &[modelos_core::gpu::program::CopyOperands],
    pointers: &[(&[u8], MappedRange<'_>)],
    mut sink: impl FnMut(Step<'_>, &mut dyn Iterator<Item = usize>) -> Result<()>,
) -> Result<()> {
    let mut port = 0;
    let mut run = |name: &[u8], request: usize, token: u32| {
        let copy = copies.get(port);
        let input = |name: &[u8]| -> Result<i64> {
            if let Some((_,v)) = pointers.iter().find(|(n,_)| *n == name) { return Ok(v.address() as i64); }
            Ok(match name {
                b"copy.source" => copy.unwrap().source as i64, b"copy.destination" => copy.unwrap().destination as i64,
                b"copy.bytes" => copy.unwrap().bytes.into(),
                b"token" => token.into(), b"request" => request as i64, b"requests" => requests.len() as i64,
                _ => return Err(modelos_core::gpu::Error::Invalid),
            })
        };
        recipe.stage(name, 0, input, &[], &mut |step, pointers| {
            if matches!(step, Step::Copy { .. }) { port += 1; }
            sink(step, pointers)
        })
    };
    // Restore every prior selection before replacing any history bank.
    for (i, _) in requests.iter().enumerate().filter(|(_, q)| q.previous != 0) {
        run(b"gdn_verify_begin", i, 0)?;
    }
    let mut token = 0;
    for (i, q) in requests.iter().enumerate() {
        for column in 0..q.tokens {
            run(b"gdn_verify_row", i, token + column)?;
        }
        token += q.tokens;
    }
    for i in 0..requests.len() { run(b"gdn_verify_end",i,0)?; }
    run(b"gdn_verify_finish",0,0)
}
