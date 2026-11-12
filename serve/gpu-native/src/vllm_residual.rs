// SPDX-License-Identifier: MIT
//! CPU arguments for unchanged vLLM Qwen3-8B residual/RMSNorm resources.
//! One symbol has TWO ABIs. Match the exact loaded binary, never its name alone.
//! No GPU implementation, arithmetic, launch, captured-address replay or tuning.
use crate::{Error, Result};

pub const ENTRY: &str = "triton_red_fused_fused_add_rms_norm_2";
pub const SEPARATE_RANGES: [[u32; 2]; 10] = [
    [0,8],[8,8],[16,8],[24,8],[32,8],[40,8],[48,4],[52,4],[56,8],[64,8],
];
pub const FINAL_RANGES: [[u32; 2]; 8] = [
    [0,8],[8,8],[16,8],[24,8],[32,4],[36,4],[40,8],[48,8],
];

/// Exact r8 runtime module resources; the cache cubins have different bytes.
/// Both production launch configurations are explicit, with no online sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant { Separate512, Separate256, Final512, Final256 }
impl Variant {
    pub fn sha256(self) -> &'static str {
        match self {
            Self::Separate512 => "fbc7b5d6ecac6299b6b068ec849675d6132115082a170f7c739ab16db4b8dfb3",
            Self::Separate256 => "239207df3e1b6d7f0b3faa89a021fccfaa3a06f404abb9a21fd4702d266f930c",
            Self::Final512 => "a0fbc73744d10e092261883b60657c6e695793caa151655f70384202c7952eb6",
            Self::Final256 => "343ab48ddb5feb96d507b1eca2bf78da12513c5352e47536fb513701b22aa562",
        }
    }
    fn separate(self) -> bool {matches!(self, Self::Separate512 | Self::Separate256)}
    fn threads(self) -> u32 {
        match self {Self::Separate512 | Self::Final512 => 512, _ => 256}
    }
    pub fn ranges(self) -> &'static [[u32;2]] {
        if self.separate() {&SEPARATE_RANGES} else {&FINAL_RANGES}
    }
}

/// Three BF16 [rows,4096] inputs in ORIGINAL order: MLP down projection,
/// attention output projection, previous residual. Weight is BF16 [4096].
/// The original source performs all reductions/additions/rounding internally;
/// especially, normalizing the rounded residual output is NOT equivalent.
#[derive(Clone, Copy)]
pub struct Inputs {
    pub rows: u32,
    pub mlp_down: u64,
    pub attention_out: u64,
    pub residual: u64,
    pub weight: u64,
}

/// Separate mode retains both outputs; Final mode overwrites mlp_down and
/// produces only normalized state. Never substitute one for the other.
#[derive(Clone, Copy)]
pub enum Outputs { Separate { residual: u64, normalized: u64 }, Final }

pub struct ResidualRms {pub inputs: Inputs, pub outputs: Outputs}
pub struct ResidualLaunch {
    pub variant: Variant,
    pub parameters: [u8;72],
    pub parameter_bytes: usize,
    pub grid: [u32;3],
    pub block: [u32;3],
    pub dynamic_shared: u32,
}
impl ResidualLaunch {
    pub fn argument(&self, index: usize) -> Result<&[u8]> {
        let &[at,n]=self.variant.ranges().get(index).ok_or(Error::Arguments)?;
        Ok(&self.parameters[at as usize..(at+n) as usize])
    }
}
fn span(pointer: u64, bytes: u64) -> Result<(u64,u64)> {
    if pointer==0 || pointer&15!=0 {return Err(Error::Invalid);}
    let end=pointer.checked_add(bytes).ok_or(Error::Bounds)?;
    if end>1<<57 {return Err(Error::Bounds);}
    Ok((pointer,end))
}
fn overlaps(a:(u64,u64), b:(u64,u64)) -> bool {a.0<b.1 && b.0<a.1}
impl ResidualRms {
    /// Builds only CPU bytes. Owner supplies complete object spans/leases and
    /// cross-op fences and retains the producer's residual state versions.
    /// Validate module SHA and symbol before dispatch. No dispatch happens here.
    pub fn build(&self, variant: Variant) -> Result<ResidualLaunch> {
        let input=self.inputs;
        let elements=u64::from(input.rows)*4096;
        if elements==0 || elements>i32::MAX as u64 {return Err(Error::Invalid);}
        let bytes=elements*2;
        let pointers=[input.mlp_down,input.attention_out,input.residual,input.weight];
        let reads=[span(pointers[0],bytes)?,span(pointers[1],bytes)?,
            span(pointers[2],bytes)?,span(pointers[3],8192)?];
        let mut p=[0u8;72];
        for(i,pointer)in pointers.into_iter().enumerate(){
            p[i*8..i*8+8].copy_from_slice(&pointer.to_le_bytes());
        }
        let scalar_at=match self.outputs {
            Outputs::Separate {residual,normalized} => {
                if !variant.separate() {return Err(Error::Invalid);}
                let a=span(residual,bytes)?;let b=span(normalized,bytes)?;
                if overlaps(a,b) || reads.iter().any(|&r| overlaps(a,r)||overlaps(b,r)) {
                    return Err(Error::Invalid);
                }
                p[32..40].copy_from_slice(&residual.to_le_bytes());
                p[40..48].copy_from_slice(&normalized.to_le_bytes());
                48
            },
            Outputs::Final => {
                if variant.separate() || reads[1..].iter().any(|&r| overlaps(reads[0],r)) {
                    return Err(Error::Invalid);
                }
                32
            },
        };
        p[scalar_at..scalar_at+4].copy_from_slice(&input.rows.to_le_bytes());
        p[scalar_at+4..scalar_at+8].copy_from_slice(&4096u32.to_le_bytes());
        Ok(ResidualLaunch {variant,parameters:p,parameter_bytes:scalar_at+24,
            grid:[input.rows,1,1],block:[variant.threads(),1,1],
            dynamic_shared:variant.threads()/8})
    }
}
