// SPDX-License-Identifier: MIT
//! Charged native layer views. Allocation, source publication and drainage
//! remain with the activation, Walk and common Step.
use super::composition::Span;
use crate::flash::{
    arch::{self, NativeLayerBuffers},
    native_moe::{GroupTables, GroupWork},
    Model,
};
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{
    memory::state::transfer::MappedRange,
    model::graph::{Graph, Places, MAX_BUFFERS},
    Error, Result,
};

#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum NativeHost {
    RouteIds,
    Input,
    Routed,
    Pointers,
    Starts,
    Count,
    Tokens,
    Destinations,
    HitDestinations,
    HitCount,
    Keep,
}
#[derive(Clone, Copy)]
pub(crate) struct NativeLayerLayout {
    pub layer: u32,
    pub capacity: u32,
    pub device: Layout,
    pub host: Layout,
    pub ports: NativeLayerBuffers,
    arena: Span,
    hidden: Span,
    hits: Span,
    graph: Span,
    fields: [Span; 11],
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
        let (n, ports) = arch::decode_layer(model, layer, false, false, &mut raw)?;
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
        let entries = u64::from(capacity) * u64::from(g.top_k);
        let rows = u64::from(capacity) * u64::from(g.n);
        let hits = append(&mut device, array::<f32>(entries * u64::from(g.n))?)?;
        let mut host = empty;
        // Only GDN has a self-commit branch; QSA shares it across both modes.
        let variants = if ports.gdn_commit.is_some() { 4 } else { 2 };
        let graph = append(&mut host, array::<u8>(variants * arch::GRAPH_BYTES as u64)?)?;
        let mut fields = [Span::default(); 11];
        for (slot, part) in fields.iter_mut().zip([
            array::<i32>(entries)?,
            array::<f32>(rows)?,
            array::<f32>(entries * u64::from(g.n))?,
            array::<u64>(entries)?,
            array::<i32>(entries + 1)?,
            array::<i32>(1)?,
            array::<i32>(entries)?,
            array::<i32>(entries)?,
            array::<i32>(entries)?,
            array::<i32>(1)?,
            array::<i32>(1)?,
        ]) {
            *slot = append(&mut host, part)?;
        }
        Ok(Self {
            layer,
            capacity,
            device: device.pad_to_align(),
            host: host.pad_to_align(),
            ports,
            arena,
            hidden,
            hits,
            graph,
            fields,
        })
    }
    pub(super) fn initialize_graphs(&self, model: &Model<'_>, cpu: &mut [u8]) -> Result<()> {
        if cpu.len() != self.host.size() { return Err(Error::Invalid); }
        let graphs = &mut cpu[self.graph.offset as usize..][..self.graph.bytes as usize];
        graphs.fill(0);
        for (variant, bytes) in graphs.chunks_exact_mut(arch::GRAPH_BYTES).enumerate() {
            arch::decode_layer(model, self.layer, variant & 2 != 0, variant & 1 != 0, bytes)?;
        }
        Ok(())
    }
    pub fn host(&self, id: NativeHost) -> Span {
        self.fields[id as usize]
    }
}

/// Only these supplied Mappings/CPU bytes are borrowed. A zero group count
/// is initialized metadata; it grants no Expert lease or transfer receipt.
pub(crate) struct NativeLayerFrame<'a> {
    pub(super) layout: NativeLayerLayout,
    rows: u32,
    hits: bool,
    graph: Graph<'a>,
    cpu: &'a [UnsafeCell<u8>],
    host: MappedRange<'a>,
    device: MappedRange<'a>,
}
impl<'a> NativeLayerFrame<'a> {
    /// # Safety
    /// Host is the MMU-fenced alias of exactly these charged CPU bytes; device
    /// is the layer's exclusive charged frame. The layout belongs to this
    /// immutable Model. All earlier readers/writers/Commit uses have drained.
    /// Hold both Objects, mappings and CPU bytes through every accepted reader,
    /// including cancellation/error/quarantine. initialize_graphs ran before
    /// binding; this initializes mutable records and no device data.
    pub unsafe fn initialize(
        layout: NativeLayerLayout,
        rows: u32,
        self_commit: bool,
        hits: bool,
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
        cpu[layout.host(NativeHost::RouteIds).offset as usize..].fill(0);
        cpu.as_mut_ptr()
            .add(layout.host(NativeHost::Keep).offset as usize)
            .cast::<u32>()
            .write(1);
        let variant = usize::from(self_commit && layout.ports.gdn_commit.is_some()) * 2 + usize::from(hits);
        let start = layout.graph.offset as usize + variant * arch::GRAPH_BYTES;
        let graph = Graph::parse(&cpu[start..][..arch::GRAPH_BYTES])?;
        let mut offsets = [0; MAX_BUFFERS];
        if graph.layout(rows, &mut offsets)? > layout.arena.bytes {
            return Err(Error::Capacity);
        }
        Ok(Self {
            layout,
            rows,
            hits,
            graph,
            cpu: core::slice::from_raw_parts(cpu.as_ptr().cast(), cpu.len()),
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
    pub fn host(&self, id: NativeHost) -> Result<MappedRange<'a>> {
        range(self.host, self.layout.host(id))
    }
    /// # Safety
    /// The owner excludes concurrent accesses unless the existing Step gives
    /// disjoint rows to CPU workers, and orders publication/drainage as usual.
    pub unsafe fn host_pointer(&self, id: NativeHost) -> *mut u8 {
        self.cpu
            .as_ptr()
            .cast::<u8>()
            .add(self.layout.host(id).offset as usize)
            .cast_mut()
    }
    /// Views for the existing CPU Expert Op, in original token/rank order.
    ///
    /// # Safety
    /// Routing/input download and prior output readers fenced. The existing
    /// source owner retains its Fill through CPU completion. Keep these views
    /// pinned and exclude conflicting accesses through that Step's drainage.
    pub(crate) unsafe fn cpu_rows(&self) -> crate::flash::walk::PromptRows {
        crate::flash::walk::PromptRows {
            ids: self.host_pointer(NativeHost::RouteIds).cast(),
            slots: core::ptr::null(),
            input: self.host_pointer(NativeHost::Input).cast(),
            output: self.host_pointer(NativeHost::Routed).cast(),
            rows: self.rows,
        }
    }
    pub(crate) fn group_tables(&self) -> Result<GroupTables<'a>> {
        Ok(GroupTables {
            pointers: self.host(NativeHost::Pointers)?,
            starts: self.host(NativeHost::Starts)?,
            counts: self.host(NativeHost::Count)?,
            tokens: self.host(NativeHost::Tokens)?,
            destinations: self.host(NativeHost::Destinations)?,
        })
    }
    /// Write the original grouped ABI using the existing Expert row iterator.
    /// Returns (groups, entries); no placement, transfer or publication occurs.
    ///
    /// # Safety
    /// Routing fenced into RouteIds. The owner supplies its selected, disjoint
    /// Expert membership and excludes all table writers/readers until it has
    /// published these words through the existing upload/coherent path. Sources
    /// and tables remain held through those consumers; this grants no readiness.
    pub(crate) unsafe fn write_group<'image>(
        &self,
        model: &Model<'image>,
        blobs: &[crate::flash::expert::ExpertBlob<'_, 'image>],
    ) -> Result<(u32, u32)> {
        use crate::flash::{cpu_layer::ExpertRows, walk::MAX_ROWS};
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let pairs = self.rows.checked_mul(g.top_k).ok_or(Error::Capacity)? as usize;
        if blobs.len() > pairs
            || blobs.iter().enumerate().any(|(i, b)| {
                !b.belongs_to(model, self.layout.layer)
                    || blobs[..i].iter().any(|old| old.expert() == b.expert())
            })
        {
            return Err(Error::Invalid);
        }
        let ids = core::slice::from_raw_parts(
            self.host_pointer(NativeHost::RouteIds).cast::<i32>(),
            pairs,
        );
        let pointers = self.host_pointer(NativeHost::Pointers).cast::<u64>();
        let starts = self.host_pointer(NativeHost::Starts).cast::<i32>();
        let count = self.host_pointer(NativeHost::Count).cast::<u32>();
        let tokens = self.host_pointer(NativeHost::Tokens).cast::<i32>();
        let destinations = self.host_pointer(NativeHost::Destinations).cast::<i32>();
        let hits = self.host_pointer(NativeHost::HitDestinations).cast::<i32>();
        let hit_count = self.host_pointer(NativeHost::HitCount).cast::<u32>();
        let first = if self.hits {
            hit_count.read() as usize
        } else {
            0
        };
        if first > pairs {
            return Err(Error::Invalid);
        }
        count.write(0);
        let mut written = 0;
        for (i, blob) in blobs.iter().enumerate() {
            pointers.add(i).write(blob.data().address());
            starts.add(i).write(written as i32);
            let mut rows = ExpertRows::new(
                ids,
                None,
                g.top_k as usize,
                self.rows as usize,
                blob.expert() as i32,
            )?;
            let mut input = [0; MAX_ROWS];
            let mut output = [0; MAX_ROWS];
            loop {
                let n = rows.next(&mut input, &mut output);
                if n == 0 {
                    break;
                }
                if written + n > pairs || self.hits && first + written + n > pairs {
                    return Err(Error::Capacity);
                }
                for j in 0..n {
                    tokens.add(written + j).write(input[j] as i32);
                    destinations.add(written + j).write(output[j] as i32);
                    if self.hits {
                        hits.add(first + written + j).write(output[j] as i32);
                    }
                }
                written += n;
            }
        }
        starts.add(blobs.len()).write(written as i32);
        count.write(blobs.len() as u32);
        if self.hits {
            hit_count.write((first + written) as u32);
        }
        Ok((blobs.len() as u32, written as u32))
    }
    pub(crate) fn group_work(
        &self,
        staged: bool,
        sub16: bool,
    ) -> Result<GroupWork<'a>> {
        Ok(GroupWork {
            mixed: self.buffer(self.layout.ports.expert_q81)?,
            hidden: range(self.device, self.layout.hidden)?,
            output: if self.hits {
                range(self.device, self.layout.hits)?
            } else {
                self.host(NativeHost::Routed)?
            },
            staged,
            sub16,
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
            V::GDN_KEEP => self.frame.host(NativeHost::Keep)?,
            V::ROUTE_READBACK => self.frame.host(NativeHost::RouteIds)?,
            V::EXPERT_INPUT => self.frame.host(NativeHost::Input)?,
            V::ROUTED_OUTPUT => self.frame.host(NativeHost::Routed)?,
            V::NATIVE_HITS => range(self.frame.device, self.frame.layout.hits)?,
            V::NATIVE_HIT_DESTINATIONS => self.frame.host(NativeHost::HitDestinations)?,
            V::NATIVE_HIT_COUNT => self.frame.host(NativeHost::HitCount)?,
            _ => return self.base.live(layer, role),
        };
        Ok((r.address(), r.bytes()))
    }
}
#[cfg(test)]
#[path = "native_frame_tests.rs"]
mod tests;
