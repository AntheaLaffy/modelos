// SPDX-License-Identifier: MIT
//! Original Q/K RoPE and attention gate geometry for Image stage publication.
pub struct QkRope {
    /// Selected original constexpr geometry: BF16, gate, partial rotary,
    /// Gemma weight shift +1 and the recorded epsilon.
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub threads: u32,
    pub shared: u32,
}
pub struct SigmoidGate {
    pub hidden: u32,
    pub head_dim: u32,
    pub tile: u32,
    pub threads: u32,
}
