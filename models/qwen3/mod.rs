// SPDX-License-Identifier: MIT
//! Qwen3 tensor semantics over a checked Image directory; no device work.
use crate::image::{Descriptor, NativeDirectory};
type Result<T> = core::result::Result<T, i32>;
const INVALID: i32 = -22;
fn require(
    directory: &NativeDirectory<'_>,
    name: &[u8],
    rows: u64,
    columns: u64,
    dtype: u32,
) -> Result<()> {
    let tensor = directory.tensor_named(name)?;
    if u64::from(tensor.rows) == rows
        && u64::from(tensor.columns) == columns
        && tensor.dtype == dtype
    {
        Ok(())
    } else {
        Err(INVALID)
    }
}
fn validate(directory: &NativeDirectory<'_>) -> Result<()> {
    let h = directory.metadata();
    if u64::from(h.tensor_count) != u64::from(h.layers) * 8 + 4 {
        return Err(INVALID);
    }
    require(
        directory,
        b"model.embed_tokens.weight",
        h.vocab as u64,
        h.hidden as u64,
        0,
    )?;
    require(
        directory,
        b"lm_head.weight",
        h.vocab as u64,
        h.hidden as u64,
        0,
    )?;
    require(directory, b"model.norm.weight", 1, h.hidden as u64, 0)?;
    for layer in 0..h.layers {
        use core::fmt::Write;
        let mut name = Name {
            data: [0; 96],
            used: 0,
        };
        write!(&mut name, "model.layers.{layer}.").map_err(|_| INVALID)?;
        let prefix = name.used;
        let shapes = [
            ("input_layernorm.weight", 1, h.hidden as u64),
            ("post_attention_layernorm.weight", 1, h.hidden as u64),
            ("self_attn.q_norm.weight", 1, h.head_dim as u64),
            ("self_attn.k_norm.weight", 1, h.head_dim as u64),
            (
                "self_attn.o_proj.weight",
                h.hidden as u64,
                u64::from(h.query_heads) * u64::from(h.head_dim),
            ),
            (
                "mlp.down_proj.weight",
                h.hidden as u64,
                h.intermediate as u64,
            ),
            (
                "self_attn.qkv_proj.weight",
                (u64::from(h.query_heads) + 2 * u64::from(h.kv_heads)) * u64::from(h.head_dim),
                h.hidden as u64,
            ),
            (
                "mlp.gate_up_proj.weight",
                2 * u64::from(h.intermediate),
                h.hidden as u64,
            ),
        ];
        for (suffix, rows, columns) in shapes {
            name.used = prefix;
            name.write_str(suffix).map_err(|_| INVALID)?;
            require(directory, &name.data[..name.used], rows, columns, 0)?;
        }
    }
    let t = directory.tensor_named(b"rotary.cos_sin")?;
    if t.rows >= h.sequence && t.columns == h.head_dim && t.dtype == u32::from(h.family == 0) {
        Ok(())
    } else {
        Err(INVALID)
    }
}

struct Name {
    data: [u8; 96],
    used: usize,
}
impl core::fmt::Write for Name {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let end = self.used.checked_add(s.len()).ok_or(core::fmt::Error)?;
        self.data
            .get_mut(self.used..end)
            .ok_or(core::fmt::Error)?
            .copy_from_slice(s.as_bytes());
        self.used = end;
        Ok(())
    }
}
/// # Safety
/// d names the checked immutable Image and stays valid through the call.
#[no_mangle]
pub unsafe extern "C" fn mos_model_qwen3_admit(d: *const Descriptor) -> i32 {
    match crate::image::native_directory(d).and_then(|directory| validate(&directory)) {
        Ok(()) => 0,
        Err(error) => error,
    }
}
