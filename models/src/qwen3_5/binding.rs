// SPDX-License-Identifier: MIT
//! Hybrid tensor semantics over the one Image and its retained mappings.
//! No allocation, upload, state ownership or device submission lives here.
use super::image::{Layer as Kind, Schema};
use crate::qwen::binding::Model;
use modelos_core::{
    gpu::{Error, Result},
    image::NativeBinding,
};

/// Runtime state ordinals; tensor addresses come from the graph's weight ports.
pub struct Layer {
    pub state_rank: u32,
    pub kind: Kind,
}

impl<'a> Model<'a, Schema<'a>> {
    pub fn bind_hybrid(binding: NativeBinding<'a>, metadata: &'a [u8]) -> Result<Self> {
        let schema = Schema::parse(metadata, *binding.directory())?;
        Self::new(binding, schema).map_err(|e| match e {
            modelos_core::image::Error::Missing => Error::Missing,
            _ => Error::Invalid,
        })
    }
    pub fn schema(&self) -> &Schema<'a> {
        &self.family
    }
    pub fn layers(&self) -> impl Iterator<Item = Result<Layer>> + '_ {
        let mut ranks = [0, 0];
        (0..self.schema().facts().layers).map(move |index| {
            let kind = self.family.layer(index)?;
            let rank = &mut ranks[usize::from(kind == Kind::Attention)];
            let state_rank = *rank;
            *rank += 1;
            Ok(Layer { state_rank, kind })
        })
    }
}
