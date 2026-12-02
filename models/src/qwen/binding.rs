// SPDX-License-Identifier: MIT
//! Shared Qwen Image binding; family data contains only tensor semantics.
use crate::qwen3_5::{image::Schema, specialization::Table};
use modelos_core::image::{Error, NativeBinding, Result};
use modelos_core::model::graph::Graph;
/// Build the common layer prefix in a bounded UTF-8 tensor name.
pub(crate) fn layer_name(
    layer: u32,
) -> core::result::Result<heapless::String<96>, core::fmt::Error> {
    use core::fmt::Write;
    let mut name = heapless::String::new();
    write!(&mut name, "model.layers.{layer}.")?;
    Ok(name)
}
pub struct Hybrid<'a> {
    pub(crate) schema: Schema<'a>,
    pub(crate) compiled: Option<Table<'a>>,
}
pub struct Model<'a, Family = ()> {
    pub binding: NativeBinding<'a>,
    pub(crate) family: Family,
    graph: Graph<'a>,
}
impl<'a, Family> Model<'a, Family> {
    pub(crate) fn new(binding: NativeBinding<'a>, family: Family) -> Result<Self> {
        let bytes = binding
            .directory()
            .tensor_inline_named(b"modelos.arch")
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        let graph = Graph::parse(bytes).map_err(|_| Error::Invalid)?;
        Ok(Self {
            binding,
            family,
            graph,
        })
    }
    /// Attach the owner's mapped banks after their residency fence.
    pub unsafe fn attach(&self, parts: &'a [modelos_core::image::MappedPart<'a>]) {
        self.binding.attach(parts);
    }
    pub fn architecture(&self) -> Graph<'a> {
        self.graph
    }
}
