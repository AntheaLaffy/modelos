// SPDX-License-Identifier: MIT
//! Charged native layer views. Allocation, source publication and drainage
//! remain with the activation, Walk and common Step.
use super::composition::Span;
use crate::flash::{
    arch::{self, NativeLayerBuffers},
    native_moe::GroupWork,
    Model,
};
use core::alloc::Layout;
use modelos_core::{
    memory::state::transfer::MappedRange,
    model::graph::{Graph, Places, MAX_BUFFERS},
    Error, Result,
};

#[derive(Clone, Copy)]
pub(crate) struct NativeLayerLayout {
    pub layer: u32,
    pub capacity: u32,
    pub device: Layout,
    pub host: Layout,
    pub ports: NativeLayerBuffers,
    arena: Span,
    hidden: Span,
    graph: Span,
    /// The GDN self-commit keep word; the routing, the expert input and the
    /// routed rows live in the walk's ports.
    keep: Span,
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
pub(super) fn range<'a>(base: MappedRange<'a>, span: Span) -> Result<MappedRange<'a>> {
    if span.offset > base.bytes() || span.bytes > base.bytes() - span.offset {
        return Err(Error::Capacity);
    }
    base.sub(span.offset, span.bytes).map_err(|_| Error::Invalid)
}
impl NativeLayerLayout {
    pub fn new(model: &Model<'_>, layer: u32, capacity: u32) -> Result<Self> {
        crate::flash::native_hc::down_key(capacity).map_err(|_| Error::Invalid)?;
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let mut raw = [0; arch::GRAPH_BYTES];
        let (n, ports) = arch::decode_layer(model, layer, false, &mut raw)?;
        let graph = Graph::parse(&raw[..n])?;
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
        // Only GDN has a self-commit branch; QSA shares it across both modes.
        let variants = if ports.gdn_commit.is_some() { 2 } else { 1 };
        let graph = append(&mut host, array::<u8>(variants * arch::GRAPH_BYTES as u64)?)?;
        let keep = append(&mut host, array::<i32>(1)?)?;
        Ok(Self {
            layer,
            capacity,
            device: device.pad_to_align(),
            host: host.pad_to_align(),
            ports,
            arena,
            hidden,
            graph,
            keep,
        })
    }
    pub(super) fn initialize_graphs(&self, model: &Model<'_>, cpu: &mut [u8]) -> Result<()> {
        if cpu.len() != self.host.size() { return Err(Error::Invalid); }
        let graphs = &mut cpu[self.graph.offset as usize..][..self.graph.bytes as usize];
        graphs.fill(0);
        for (variant, bytes) in graphs.chunks_exact_mut(arch::GRAPH_BYTES).enumerate() {
            arch::decode_layer(model, self.layer, variant != 0, bytes)?;
        }
        Ok(())
    }
    pub fn keep(&self) -> Span {
        self.keep
    }
}

/// Only these supplied Mappings/CPU bytes are borrowed. A zero group count
/// is initialized metadata; it grants no Expert lease or transfer receipt.
pub(crate) struct NativeLayerFrame<'a> {
    pub(super) layout: NativeLayerLayout,
    rows: u32,
    graph: Graph<'a>,
    host: MappedRange<'a>,
    device: MappedRange<'a>,
}
impl<'a> NativeLayerFrame<'a> {
    /// # Safety
    /// Host is the MMU-fenced alias of exactly these charged CPU bytes; device
    /// is the layer's exclusive charged frame. The layout belongs to this
    /// immutable Model. All earlier readers/writers/Commit uses have drained.
    /// Hold both Objects, mappings and CPU bytes through every accepted reader,
    /// including cancellation and error. initialize_graphs ran before
    /// binding; this initializes mutable records and no device data.
    pub unsafe fn initialize(
        layout: NativeLayerLayout,
        rows: u32,
        self_commit: bool,
        cpu: &'a mut [u8],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        if rows == 0
            || rows > layout.capacity
            || self_commit && rows != 1
            || cpu.len() != layout.host.size()
            || cpu.as_ptr() as usize % layout.host.align() != 0
        {
            return Err(Error::Invalid);
        }
        let host = range(
            host,
            Span {
                offset: 0,
                bytes: layout.host.size() as u64,
            },
        )?;
        let device = range(
            device,
            Span {
                offset: 0,
                bytes: layout.device.size() as u64,
            },
        )?;
        cpu.as_mut_ptr()
            .add(layout.keep.offset as usize)
            .cast::<u32>()
            .write(1);
        let variant = usize::from(self_commit && layout.ports.gdn_commit.is_some());
        let start = layout.graph.offset as usize + variant * arch::GRAPH_BYTES;
        let graph = Graph::parse(&cpu[start..][..arch::GRAPH_BYTES])?;
        let mut offsets = [0; MAX_BUFFERS];
        if graph.layout(rows, &mut offsets)? > layout.arena.bytes {
            return Err(Error::Capacity);
        }
        Ok(Self {
            layout,
            rows,
            graph,
            host,
            device,
        })
    }
    pub fn graph(&self) -> &Graph<'a> {
        &self.graph
    }
    pub fn arena(&self) -> Result<MappedRange<'a>> {
        range(self.device, self.layout.arena)
    }
    pub fn buffer(&self, index: u32) -> Result<MappedRange<'a>> {
        let mut offsets = [0; MAX_BUFFERS];
        self.graph.layout(self.rows, &mut offsets)?;
        let bytes = self.graph.buffer_bytes(index, self.rows)?;
        range(
            self.arena()?,
            Span {
                offset: offsets[index as usize],
                bytes,
            },
        )
    }
    /// The layer's grouped Experts, writing their routed rows to `output`.
    pub(crate) fn group_work(&self, output: MappedRange<'a>) -> Result<GroupWork<'a>> {
        Ok(GroupWork {
            mixed: self.buffer(self.layout.ports.expert_q81)?,
            hidden: range(self.device, self.layout.hidden)?,
            output,
            staged: false,
            sub16: true,
        })
    }
    pub fn places<'p>(
        &'p self,
        base: &'p dyn Places,
        residual: MappedRange<'a>,
        previous: Option<(MappedRange<'a>, MappedRange<'a>)>,
    ) -> NativeLayerPlaces<'p, 'a> {
        NativeLayerPlaces {
            frame: self,
            base,
            residual,
            previous,
        }
    }
}
pub(crate) struct NativeLayerPlaces<'p, 'a> {
    frame: &'p NativeLayerFrame<'a>,
    base: &'p dyn Places,
    residual: MappedRange<'a>,
    previous: Option<(MappedRange<'a>, MappedRange<'a>)>,
}
impl Places for NativeLayerPlaces<'_, '_> {
    fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        self.base.weight(layer, role)
    }
    fn state(&self, group: u32) -> Result<(u64, u64)> {
        self.base.state(group)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        use crate::flash::vocabulary as V;
        if layer != self.frame.layout.layer {
            return Err(Error::Invalid);
        }
        let r = match role {
            V::NATIVE_RESIDUAL => self.residual,
            V::NATIVE_BLOCK_OUTPUT => self.previous.ok_or(Error::Invalid)?.0,
            V::NATIVE_INJECTION => self.previous.ok_or(Error::Invalid)?.1,
            V::GDN_KEEP => range(self.frame.host, self.frame.layout.keep)?,
            _ => return self.base.live(layer, role),
        };
        Ok((r.address(), r.bytes()))
    }
}
#[cfg(test)]
#[path = "native_frame_tests.rs"]
mod tests;
