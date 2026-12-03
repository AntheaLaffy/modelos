// SPDX-License-Identifier: MIT
//! Charged native layer views. Allocation, source publication and drainage
//! remain with the activation, Walk and common Step.
use super::composition::Span;
use crate::flash::{
    native_layer::NativeLayerBuffers,
    native_moe::GroupWork,
    Model,
};
use core::alloc::Layout;
use modelos_core::{
    memory::state::transfer::MappedRange,
    model::graph::{Graph, MAX_BUFFERS},
    Error, Result,
};

#[derive(Clone, Copy)]
pub(crate) struct NativeLayerLayout<'a> {
    pub(super) graphs: [Graph<'a>; 2],
    pub device: Layout,
    pub host: Layout,
    pub ports: NativeLayerBuffers,
    arena: Span,
    hidden: Span,
    /// The GDN self-commit keep word; the routing, the expert input and the
    /// routed rows live in the walk's ports.
    pub(super) keep: Span,
}
pub(super) fn append(layout: &mut Layout, part: Layout) -> Result<Span> {
    let part = part.align_to(256).map_err(|_| Error::Capacity)?;
    let (next, offset) = layout.extend(part).map_err(|_| Error::Capacity)?;
    *layout = next;
    Ok(Span {
        offset: offset as u64,
        bytes: part.size() as u64,
    })
}
pub(super) fn array<T>(n: u64) -> Result<Layout> {
    Layout::array::<T>(usize::try_from(n).map_err(|_| Error::Capacity)?)
        .map_err(|_| Error::Capacity)
}
impl<'a> NativeLayerLayout<'a> {
    pub fn new(model: &Model<'a>, layer: u32, capacity: u32) -> Result<Self> {
        crate::flash::native_hc::down_key(capacity).map_err(|_| Error::Invalid)?;
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let graph = Graph::parse(model.architecture(7 + layer * 2)?)?;
        let ports = NativeLayerBuffers::parse(&graph)?;
        let mut offsets = [0; MAX_BUFFERS];
        let arena_bytes = graph.layout(capacity, &mut offsets)?;
        let empty = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        let mut device = empty;
        let arena = append(&mut device, array::<u8>(arena_bytes)?)?;
        let hidden = append(
            &mut device,
            array::<u8>(
                crate::flash::native_mmvq::q8_bytes(g.ff, capacity).map_err(|_| Error::Invalid)?
                    * u64::from(g.top_k),
            )?,
        )?;
        let mut host = empty;
        let keep = append(&mut host, array::<i32>(1)?)?;
        Ok(Self {
            graphs: [graph, if ports.gdn_commit.is_some() {
                Graph::parse(model.architecture(8 + layer * 2)?)?
            } else { graph }],
            device: device.pad_to_align(),
            host: host.pad_to_align(),
            ports,
            arena,
            hidden,
            keep,
        })
    }
}

/// Only these supplied Mappings/CPU bytes are borrowed. A zero group count
/// is initialized metadata; it grants no Expert lease or transfer receipt.
pub(crate) struct NativeLayerFrame<'a> {
    pub(super) layout: &'a NativeLayerLayout<'a>,
    pub(super) rows: u32,
    pub(super) self_commit: bool,
    pub(super) offsets: [u64; MAX_BUFFERS],
    pub(super) host: MappedRange<'a>,
    pub(super) device: MappedRange<'a>,
}
impl<'a> NativeLayerFrame<'a> {
    pub fn graph(&self) -> &Graph<'a> {
        &self.layout.graphs[usize::from(self.self_commit)]
    }
    pub fn arena(&self) -> MappedRange<'a> {
        self.device.sub(self.layout.arena.offset, self.layout.arena.bytes)
    }
    pub fn buffer(&self, index: u32) -> Result<MappedRange<'a>> {
        let bytes = self.graph().buffer_bytes(index, self.rows)?;
        Ok(self.arena().sub(self.offsets[index as usize], bytes))
    }
    /// The layer's grouped Experts, writing their routed rows to `output`.
    pub(crate) fn group_work(&self, output: MappedRange<'a>) -> Result<GroupWork<'a>> {
        Ok(GroupWork {
            mixed: self.buffer(self.layout.ports.expert_q81)?,
            hidden: self.device.sub(self.layout.hidden.offset, self.layout.hidden.bytes),
            output,
            staged: false,
            sub16: true,
        })
    }
    pub fn keep(&self) -> MappedRange<'a> {
        self.host.sub(self.layout.keep.offset, self.layout.keep.bytes)
    }
}
