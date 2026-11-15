// SPDX-License-Identifier: MIT
//! CPU arguments for one unchanged Qwen3-8B vLLM production binary.
//! The actual r8 module59 differs from the compiler-cache cubin. Admit only
//! this runtime module origin and entry; no source compilation or GPU code.
use crate::models::qwen3::native::{Error, Result};

pub const ENTRY: &str = "triton_red_fused__to_copy_embedding_rms_norm_0";
pub const CUBIN_ORIGIN: &str =
    "vllm032-r8/module-326-59.cubin";
pub const RANGES: [[u32; 2]; 9] = [
    [0,8],[8,8],[16,8],[24,8],[32,8],[40,4],[44,4],[48,8],[56,8],
];

/// Source signature: i32 token IDs, BF16 embedding table and norm weight,
/// then distinct raw embedding and normalized outputs. Epsilon=1e-6 is in
/// the original binary. Owner guarantees IDs in the selected vocabulary, all complete
/// leases/dependencies, and retains BOTH outputs (raw feeds residual state).
/// This inactive descriptor neither dereferences tokens nor launches work.
#[derive(Clone, Copy)]
pub struct EmbeddingRms {
    pub hidden:u32,
    pub vocabulary:u32,
    pub rows: u32,
    pub token_ids_i32: u64,
    pub embedding_weight: u64,
    pub norm_weight: u64,
    pub raw_embedding: u64,
    pub normalized: u64,
}
pub struct EmbeddingLaunch {
    pub parameters: [u8;64],
    pub grid: [u32;3],
    pub block: [u32;3],
    pub dynamic_shared: u32,
}
impl EmbeddingLaunch {
    pub fn argument(&self, index: usize) -> Result<&[u8]> {
        let &[offset,bytes]=RANGES.get(index).ok_or(Error::Arguments)?;
        Ok(&self.parameters[offset as usize..(offset+bytes) as usize])
    }
}
fn span(pointer: u64, bytes: u64) -> Result<(u64,u64)> {
    if pointer==0 || pointer&15!=0 || pointer>=1<<57 {return Err(Error::Invalid);}
    let end=pointer.checked_add(bytes).ok_or(Error::Bounds)?;
    if end>1<<57 {return Err(Error::Bounds);}
    Ok((pointer,end))
}
impl EmbeddingRms {
    pub fn build(&self) -> Result<EmbeddingLaunch> {
        if self.rows==0 || self.hidden==0 || self.vocabulary==0 {return Err(Error::Invalid);}
        let elements=u64::from(self.rows)*u64::from(self.hidden);
        // Original output row indexing is i32; table indexing widens IDs.
        if elements>i32::MAX as u64 {return Err(Error::Bounds);}
        let pointers=[self.token_ids_i32,self.embedding_weight,self.norm_weight,
                      self.raw_embedding,self.normalized];
        let spans=[span(pointers[0],u64::from(self.rows)*4)?,
            span(pointers[1],u64::from(self.vocabulary).checked_mul(u64::from(self.hidden)).and_then(|v|v.checked_mul(2)).ok_or(Error::Bounds)?)?,
            span(pointers[2],u64::from(self.hidden)*2)?,
            span(pointers[3],elements*2)?,span(pointers[4],elements*2)?];
        // The producer allocates two outputs; neither may clobber an input
        // or the raw embedding the second pass reads for normalization.
        for output in 3..5 {
            for input in 0..output {
                if spans[output].0<spans[input].1 && spans[input].0<spans[output].1 {
                    return Err(Error::Invalid);
                }
            }
        }
        let mut parameters=[0u8;64];
        for (i,pointer) in pointers.iter().enumerate() {
            parameters[i*8..i*8+8].copy_from_slice(&pointer.to_le_bytes());
        }
        parameters[40..44].copy_from_slice(&self.rows.to_le_bytes());
        parameters[44..48].copy_from_slice(&self.hidden.to_le_bytes());
        // Original global/profile scratch sizes are zero; both pointers NULL.
        Ok(EmbeddingLaunch{parameters,grid:[self.rows,1,1],block:[256,1,1],dynamic_shared:32})
    }
}
