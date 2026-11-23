// SPDX-License-Identifier: MIT
//! One charged window retains the prelude, every layer's Commit inputs and
//! the head. The owner supplies storage and orders the existing Step fences.
use super::{
    composition::Span,
    native_frame::{append, array, range},
    NativeInputFrame, NativeInputLayout, NativeInputPlaces, NativeLayerFrame, NativeLayerLayout,
};
use crate::flash::{arch, Model};
use core::alloc::Layout;
use modelos_core::{
    memory::state::transfer::MappedRange,
    model::graph::{Graph, Places, MAX_BUFFERS},
    Error, Result,
};

#[derive(Clone, Copy)]
pub struct NativeWindowLayout {
    pub capacity: u32,
    pub layers: u32,
    pub host: Layout,
    pub device: Layout,
    inputs: NativeInputLayout,
    frames: Span,
    input_host: Span,
    input_device: Span,
    head_graph: Span,
    head_device: Span,
    ple_graph: Span,
    ple_device: Span,
}
impl NativeWindowLayout {
    pub fn new(model: &Model<'_>, capacity: u32) -> Result<Self> {
        let inputs = NativeInputLayout::new(model, capacity)?;
        let layers = model.experts().layers();
        let mut host = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        let mut device = host;
        // These are the actual retained frame descriptors, in the same charged
        // RAM Object as their backing. No depth-sized array lives on the stack.
        let frames = append(&mut host, array::<NativeLayerFrame<'_>>(u64::from(layers))?)?;
        let input_host = append(&mut host, inputs.host)?;
        let input_device = append(&mut device, inputs.device)?;
        for layer in 0..layers {
            let layout = NativeLayerLayout::new(model, layer, capacity)?;
            append(&mut host, layout.host)?;
            append(&mut device, layout.device)?;
        }
        let ple_graph = append(&mut host, array::<u8>(arch::GRAPH_BYTES as u64)?)?;
        let mut raw = [0; arch::GRAPH_BYTES];
        let n = arch::decode_ple(model, &mut raw)?;
        let graph = Graph::parse(&raw[..n])?;
        let mut offsets = [0; MAX_BUFFERS];
        let ple_device = append(
            &mut device,
            array::<u8>(graph.layout(capacity, &mut offsets)?)?,
        )?;
        let head_graph = append(&mut host, array::<u8>(arch::GRAPH_BYTES as u64)?)?;
        let mut raw = [0; arch::GRAPH_BYTES];
        let n = arch::decode_head(model, &mut raw)?;
        let graph = Graph::parse(&raw[..n])?;
        let mut offsets = [0; MAX_BUFFERS];
        let head_device = append(
            &mut device,
            array::<u8>(graph.layout(capacity, &mut offsets)?)?,
        )?;
        Ok(Self {
            capacity,
            layers,
            host: host.pad_to_align(),
            device: device.pad_to_align(),
            inputs,
            frames,
            input_host,
            input_device,
            head_graph,
            head_device,
            ple_graph,
            ple_device,
        })
    }
}

pub enum NativeCommitInputs<'a> {
    Gdn {
        qkv: MappedRange<'a>,
        convolved: MappedRange<'a>,
        gate: MappedRange<'a>,
        beta: MappedRange<'a>,
        z: MappedRange<'a>,
        value: MappedRange<'a>,
    },
    Qsa {
        index_key: MappedRange<'a>,
        snapshot: MappedRange<'a>,
    },
}

#[derive(Clone, Copy)]
pub struct NativeWindowFrame<'a> {
    layout: NativeWindowLayout,
    inputs: NativeInputFrame<'a>,
    layers: &'a [NativeLayerFrame<'a>],
    head: Graph<'a>,
    head_arena: MappedRange<'a>,
    ple: Graph<'a>,
    ple_arena: MappedRange<'a>,
}
impl<'a> NativeWindowFrame<'a> {
    /// # Safety
    /// CPU/host are exactly the same exclusive charged RAM and device is the
    /// charged workspace, all MMU-fenced. The layout belongs to this Model.
    /// No prior reader, writer or state Commit is live. Retain both Objects,
    /// mappings and CPU storage through every accepted consumer, including
    /// cancellation/error/quarantine. Only CPU records are initialized here;
    /// no upload, source publication, state Commit or execution is implied.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn initialize(
        layout: NativeWindowLayout,
        model: &Model<'_>,
        tokens: &[u32],
        position: u32,
        self_commit: bool,
        hits: bool,
        cpu: &'a mut [u8],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        if cpu.len() != layout.host.size()
            || cpu.as_ptr() as usize % layout.host.align() != 0
            || tokens.is_empty()
            || tokens.len() > layout.capacity as usize
            || self_commit && tokens.len() != 1
        {
            return Err(Error::Invalid);
        }
        range(
            host,
            Span {
                offset: 0,
                bytes: layout.host.size() as u64,
            },
        )?;
        range(
            device,
            Span {
                offset: 0,
                bytes: layout.device.size() as u64,
            },
        )?;
        let (descriptors, cpu) = cpu.split_at_mut(layout.input_host.offset as usize);
        let frames = descriptors
            .as_mut_ptr()
            .add(layout.frames.offset as usize)
            .cast::<NativeLayerFrame<'a>>();
        let (input, mut cpu) = cpu.split_at_mut(layout.input_host.bytes as usize);
        let inputs = NativeInputFrame::initialize(
            layout.inputs,
            model,
            tokens,
            position,
            input,
            range(host, layout.input_host)?,
            range(device, layout.input_device)?,
        )?;
        let mut host_layout = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        append(
            &mut host_layout,
            array::<NativeLayerFrame<'_>>(u64::from(layout.layers))?,
        )?;
        append(&mut host_layout, layout.inputs.host)?;
        let mut device_layout = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        append(&mut device_layout, layout.inputs.device)?;
        let mut consumed = layout.input_host.offset + layout.input_host.bytes;
        for layer in 0..layout.layers {
            let part = NativeLayerLayout::new(model, layer, layout.capacity)?;
            let h = append(&mut host_layout, part.host)?;
            let d = append(&mut device_layout, part.device)?;
            let (_, tail) = cpu.split_at_mut((h.offset - consumed) as usize);
            let (bytes, tail) = tail.split_at_mut(h.bytes as usize);
            cpu = tail;
            consumed = h.offset + h.bytes;
            frames
                .add(layer as usize)
                .write(NativeLayerFrame::initialize(
                    part,
                    model,
                    inputs.rows(),
                    self_commit,
                    hits,
                    bytes,
                    range(host, h)?,
                    range(device, d)?,
                )?);
        }
        let (_, cpu) = cpu.split_at_mut((layout.ple_graph.offset - consumed) as usize);
        let (ple_bytes, cpu) = cpu.split_at_mut(layout.ple_graph.bytes as usize);
        let n = arch::decode_ple(model, ple_bytes)?;
        let ple = Graph::parse(&ple_bytes[..n])?;
        let consumed = layout.ple_graph.offset + layout.ple_graph.bytes;
        let (_, cpu) = cpu.split_at_mut((layout.head_graph.offset - consumed) as usize);
        let (bytes, _) = cpu.split_at_mut(layout.head_graph.bytes as usize);
        let n = arch::decode_head(model, bytes)?;
        Ok(Self {
            layout,
            inputs,
            layers: core::slice::from_raw_parts(frames, layout.layers as usize),
            head: Graph::parse(&bytes[..n])?,
            head_arena: range(device, layout.head_device)?,
            ple,
            ple_arena: range(device, layout.ple_device)?,
        })
    }
    pub fn layout(&self) -> NativeWindowLayout {
        self.layout
    }
    pub fn inputs(&self) -> &NativeInputFrame<'a> {
        &self.inputs
    }
    pub fn layer(&self, layer: u32) -> Result<&NativeLayerFrame<'a>> {
        self.layers.get(layer as usize).ok_or(Error::Invalid)
    }
    pub fn ple(&self) -> &Graph<'a> {
        &self.ple
    }
    pub fn ple_arena(&self) -> MappedRange<'a> {
        self.ple_arena
    }
    pub fn ple_buffer(&self, index: u32) -> Result<MappedRange<'a>> {
        let mut offsets = [0; MAX_BUFFERS];
        self.ple.layout(self.inputs.rows(), &mut offsets)?;
        range(
            self.ple_arena,
            Span {
                offset: *offsets.get(index as usize).ok_or(Error::Invalid)?,
                bytes: self.ple.buffer_bytes(index, self.inputs.rows())?,
            },
        )
    }
    /// Per-row post-advance PLE histories. The owner keeps these frozen until
    /// its accepted-prefix Commit drains; this view publishes no Commit.
    pub fn ple_snapshots(&self) -> Result<MappedRange<'a>> {
        self.ple_buffer(arch::decode_ple_buffer::SNAPSHOTS)
    }
    pub fn head(&self) -> &Graph<'a> {
        &self.head
    }
    pub fn head_arena(&self) -> MappedRange<'a> {
        self.head_arena
    }
    pub fn head_buffer(&self, index: u32) -> Result<MappedRange<'a>> {
        let mut offsets = [0; MAX_BUFFERS];
        self.head.layout(self.inputs.rows(), &mut offsets)?;
        range(
            self.head_arena,
            Span {
                offset: *offsets.get(index as usize).ok_or(Error::Invalid)?,
                bytes: self.head.buffer_bytes(index, self.inputs.rows())?,
            },
        )
    }
    /// Shadow inputs retained for the existing state owner. This is no Commit.
    pub fn commit_inputs(&self, layer: u32) -> Result<NativeCommitInputs<'a>> {
        let frame = self.layer(layer)?;
        let ports = frame.layout().ports;
        match (ports.gdn_commit, ports.qsa_commit) {
            (Some([q, c, g, b, z, v]), None) => Ok(NativeCommitInputs::Gdn {
                qkv: frame.buffer(q)?,
                convolved: frame.buffer(c)?,
                gate: frame.buffer(g)?,
                beta: frame.buffer(b)?,
                z: frame.buffer(z)?,
                value: frame.buffer(v)?,
            }),
            (None, Some([k, s])) => Ok(NativeCommitInputs::Qsa {
                index_key: frame.buffer(k)?,
                snapshot: frame.buffer(s)?,
            }),
            _ => Err(Error::Invalid),
        }
    }
    pub fn places<'p>(
        &'p self,
        layer: u32,
        base: &'p dyn Places,
    ) -> Result<NativeWindowPlaces<'p, 'a>> {
        self.layer(layer)?;
        Ok(NativeWindowPlaces {
            window: self,
            layer,
            base,
        })
    }
    /// Head and MTP consume the final raw residual, independently of the head's
    /// mixed output. Its final layer write must have fenced before their use.
    pub fn head_places<'p>(&'p self, base: &'p dyn Places) -> NativeInputPlaces<'p, 'a> {
        self.inputs.places(base)
    }
}
pub struct NativeWindowPlaces<'p, 'a> {
    window: &'p NativeWindowFrame<'a>,
    layer: u32,
    base: &'p dyn Places,
}
impl Places for NativeWindowPlaces<'_, '_> {
    fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        self.base.weight(layer, role)
    }
    fn state(&self, group: u32) -> Result<(u64, u64)> {
        self.base.state(group)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        if layer != self.layer {
            return Err(Error::Invalid);
        }
        let previous = if layer > 1 {
            let frame = self.window.layer(layer - 1)?;
            let ports = frame.layout().ports;
            Some((
                frame.buffer(ports.combined)?,
                frame.buffer(ports.injection)?,
            ))
        } else {
            None
        };
        let inputs = self.window.inputs.places(self.base);
        self.window
            .layer(layer)?
            .places(&inputs, self.window.inputs.residual()?, previous)
            .live(layer, role)
    }
}
#[cfg(test)]
#[path = "native_window_tests.rs"]
mod tests;
