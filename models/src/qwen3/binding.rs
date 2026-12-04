// SPDX-License-Identifier: MIT
//! Dense Qwen tensor semantics over the shared Image binding.
use crate::qwen::binding::Model;
use modelos_core::image::{Error, Result};
const INVALID: Error = Error::Invalid;
impl<'a> Model<'a> {
    pub fn bind_dense(binding: modelos_core::image::NativeBinding<'a>) -> Result<Self> {
        let bytes = binding
            .directory()
            .tensor_inline_named(b"modelos.recipe")?
            .ok_or(INVALID)?;
        let recipe = modelos_core::gpu::program::Recipe::parse(bytes).map_err(|_| INVALID)?;
        Self::new(binding, recipe)
    }
}
