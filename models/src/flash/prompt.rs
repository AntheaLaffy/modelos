use modelos_core::image::{record as read, records};
use modelos_core::{Error, Result};
// SPDX-License-Identifier: MIT
use core::{mem::size_of, ptr};
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Header {
    magic: [u8; 8],
    version: u32,
    header: u32,
    bytes: u64,
    modules: u32,
    kernels: u32,
    mmq: u32,
    quantize: u32,
    module_at: u32,
    entry_at: u32,
    mmq_at: u32,
    quantize_at: u32,
    names: u32,
    payload: u32,
    pub nv_module: u32,
    pub nv_asm: u32,
    chunk: u32,
    flags: u32,
    weights: u64,
    weight_bytes: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PromptModule {
    pub offset: u64,
    pub bytes: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    module: u32,
    name: u32,
    ordinal: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct PromptEntry<'a> {
    pub module: u32,
    pub name: &'a str,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PromptMmq {
    pub kind: u32,
    pub fallback: u32,
    pub j: u32,
    pub i: u32,
    pub threads: u32,
    pub stream_k: u32,
    pub shared: u32,
    pub layout: u32,
    pub kernel: u32,
    pub fixup: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct NativeHeader {
    count: u32,
    offset: u32,
    _device_class: u32,
    _reserved: u32,
}
/// Original-library MMVQ entry, argument layout and launch geometry, fixed by the Image.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptNativeMmvq {
    pub kind: u32,
    pub inputs: u32,
    pub columns: u32,
    pub outputs: u32,
    pub kernel: u32,
    pub layout: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
}
pub struct Prompt<'a> {
    data: &'a [u8],
    pub header: Header,
    weights: super::weights::Weights<'a>,
    modules: &'a [[u8; size_of::<PromptModule>()]],
    entries: &'a [[u8; size_of::<Entry>()]],
    mmq: &'a [[u8; size_of::<PromptMmq>()]],
    quantize: &'a [[u8; 8]],
    native: &'a [[u8; size_of::<PromptNativeMmvq>()]],
}
impl<'a> Prompt<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let h: Header = unsafe { read(data, 0) }?;
        if h.magic != *b"MOSPRM01"
            || (h.version, h.header) != (8, 112)
            || h.bytes != data.len() as u64
            || h.weights > u64::from(h.payload)
            || h.payload as usize > data.len()
        {
            return Err(Error::Invalid);
        }
        let native: NativeHeader = unsafe { read(data, size_of::<Header>() as u64) }?;
        let p = Prompt {
            data,
            header: h,
            weights: super::weights::parse(&data[h.weights as usize..h.payload as usize])?,
            modules: records(data, h.module_at.into(), h.modules)?,
            entries: records(data, h.entry_at.into(), h.kernels)?,
            mmq: records(data, h.mmq_at.into(), h.mmq)?,
            quantize: records(data, h.quantize_at.into(), h.quantize)?,
            native: records(data, native.offset.into(), native.count)?,
        };
        for n in 0..h.modules {
            let m = p.module_source(n);
            let end = m.offset.checked_add(m.bytes).ok_or(Error::Invalid)?;
            data.get(m.offset as usize..usize::try_from(end).map_err(|_| Error::Invalid)?)
                .ok_or(Error::Invalid)?;
        }
        for row in p.entries {
            let e: Entry = unsafe { ptr::read_unaligned(row.as_ptr().cast()) };
            if e.module == u32::MAX { continue; }
            let tail = data.get(e.name as usize..h.weights as usize).ok_or(Error::Invalid)?;
            let n = tail.iter().position(|&b| b == 0).ok_or(Error::Invalid)?;
            core::str::from_utf8(&tail[..n]).map_err(|_| Error::Invalid)?;
        }
        Ok(p)
    }
    pub fn kernels(&self) -> u32 {
        self.header.kernels
    }
    pub fn mmq_rows(&self) -> u32 {
        self.header.mmq
    }
    pub fn native_mmvq(&self, index: u32) -> PromptNativeMmvq {
        unsafe { ptr::read_unaligned(self.native[index as usize].as_ptr().cast()) }
    }
    pub fn native_mmvq_for(&self, kind: u32, inputs: u32, columns: u32, outputs: u32) -> Option<PromptNativeMmvq> {
        (0..self.native.len() as u32).map(|index| self.native_mmvq(index))
            .find(|row| (row.kind, row.inputs, row.columns, row.outputs) == (kind, inputs, columns, outputs))
    }
    pub fn chunk(&self) -> u32 {
        self.header.chunk
    }
    pub fn flags(&self) -> u32 {
        self.header.flags
    }
    pub fn weights(&self) -> &super::weights::Weights<'a> {
        &self.weights
    }
    pub fn module_source(&self, index: u32) -> PromptModule {
        unsafe { ptr::read_unaligned(self.modules[index as usize].as_ptr().cast()) }
    }
    pub fn module(&self, index: u32) -> &'a [u8] {
        let m = self.module_source(index);
        &self.data[m.offset as usize..(m.offset + m.bytes) as usize]
    }
    /// The published Registry role bytes; aliases borrow the same role value.
    pub fn program_role(&self, index: u32) -> &'a [u8] {
        &self.entries[index as usize][8..12]
    }
    /// Cold catalogue enumeration order for module loading.
    pub fn program_ordinal(&self, index: u32) -> u32 {
        unsafe { ptr::read_unaligned(self.entries[index as usize].as_ptr().cast::<Entry>()) }.ordinal
    }
    pub fn kernel(&self, index: u32) -> Option<PromptEntry<'a>> {
        let e: Entry = unsafe { ptr::read_unaligned(self.entries[index as usize].as_ptr().cast()) };
        if e.module == u32::MAX { return None; }
        let tail = &self.data[e.name as usize..self.header.weights as usize];
        let n = tail.iter().position(|&b| b == 0).unwrap();
        Some(PromptEntry {
            module: e.module, name: unsafe { core::str::from_utf8_unchecked(&tail[..n]) },
        })
    }
    /// The catalogue row of the kernel whose name contains every needle.
    pub fn find(&self, needles: &[&str]) -> Option<u32> {
        (0..self.kernels()).find(|&i| self.kernel(i).is_some_and(|e| needles.iter().all(|n| e.name.contains(n))))
    }
    pub fn mmq(&self, index: u32) -> PromptMmq {
        unsafe { ptr::read_unaligned(self.mmq[index as usize].as_ptr().cast()) }
    }
    pub fn quantize(&self, index: u32) -> [Option<u32>; 2] {
        let row: [u32; 2] = unsafe { ptr::read_unaligned(self.quantize[index as usize].as_ptr().cast()) };
        row.map(|k| if k == self.kernels() { None } else { Some(k) })
    }
}

#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;
#[cfg(test)]
#[path = "../../../tests/support/gpu_program.rs"]
mod capacity_support;
#[cfg(test)]
mod capacity_tests {
    extern crate std;
    use super::*;
    use crate::flash::{
        arch,
        runtime::{CompositionFrame, CompositionLayout, HostBuffer},
        walk::Filler,
        Model,
    };
    use modelos_core::{
        memory::{state::transfer::MappedRange, Kind, Range, Tier},
        model::{graph::Graph, join::Strategy},
    };
    use std::{
        alloc::{alloc_zeroed, dealloc, Layout},
        vec,
    };

    #[test]
    fn native_row_storage_uses_declared_passes_instead_of_capture_rows() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(|| {
                let data = crate::flash::runtime::tests::physical_parts().unwrap();
                let mut model = Model::parse(&data).unwrap();
                let capacity = model.execution_rows();
                let mut input_bytes = None;
                for chunk in [1, 8, 16, 2949] {
                    // Capture metadata cannot enlarge the serving allocation.
                    model.prompt.header.chunk = chunk;
                    assert_eq!(model.prompt().chunk(), chunk);
                    assert_eq!(model.execution_rows(), capacity);
                    assert_eq!(model.facts().rows, capacity);
                    let graph = Graph::parse(model.architecture(0).unwrap()).unwrap();
                    let layout = CompositionLayout::new(&model, &graph, 80, 512, crate::flash::state::allocation::StateLayout::for_model(&model).unwrap().demand_tail(&model).as_ref()).unwrap();
                    assert_eq!(layout.capacity, capacity);
                    assert_eq!(
                        layout.host(HostBuffer::RouteIds).bytes,
                        u64::from(capacity) * u64::from(layout.top_k) * 4,
                    );
                    let g = model.prompt().weights().geometry();
                    // Input storage also retains shared CPU conversion scratch.
                    let input = layout.host(HostBuffer::Input).bytes;
                    assert_eq!(input, *input_bytes.get_or_insert(input));
                    assert!(input >= u64::from(capacity) * u64::from(g.n) * 4);
                    // Charged metadata initializes Join for every physical row.
                    let allocation = Layout::from_size_align(
                        layout.frame.size().next_multiple_of(4096),
                        2 << 20,
                    )
                    .unwrap();
                    let cpu = unsafe { alloc_zeroed(allocation) };
                    assert!(!cpu.is_null());
                    let mut owner = super::capacity_support::Owner::new();
                    let physical = Range {
                        address: cpu as u64,
                        bytes: allocation.size() as u64,
                    };
                    owner.memory.add_range(Tier::Ram, physical).unwrap();
                    let object = owner
                        .memory
                        .import(Kind::Program, Tier::Ram, physical)
                        .unwrap();
                    let host = owner.map_object(object, 0xd700000000);
                    let arena = owner.map(0xd800000000, layout.arena_bytes);
                    let frame = unsafe {
                        CompositionFrame::initialize(
                            layout,
                            &model,
                            core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
                        )
                    }
                    .unwrap();
                    assert_eq!(frame.layout.capacity, capacity);
                    let mut c = unsafe {
                        frame.finish(
                            graph,
                            MappedRange::new(&host, 0, layout.frame.size() as u64),
                            MappedRange::new(&arena, 0, layout.arena_bytes),
                        )
                    };
                    let keys = vec![0; (capacity * layout.top_k) as usize];
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            keys.as_ptr(), c.host_pointer(HostBuffer::RouteIds).cast::<i32>(),
                            keys.len(),
                        );
                    }
                    let strategies = vec![Strategy::Probe as u32; layout.layers as usize];
                    let targets = vec![2u32; layout.layers as usize * layout.experts as usize];
                    unsafe { c.join_bank().publish(&strategies, &targets, 256, 32) }.unwrap();
                    assert_eq!(unsafe { c.join_bank().layer(0) }.strategy, Strategy::Probe);
                    for loaded in [false, true] {
                        if loaded {
                            let strategies = vec![Strategy::Resident as u32; layout.layers as usize];
                            let targets = vec![2u32; layout.layers as usize * layout.experts as usize];
                            unsafe { c.join_bank().publish(&strategies, &targets, 256, 32) }.unwrap();
                        }
                        unsafe { c.host_pointer(HostBuffer::RouteIds).cast::<i32>().write(-1); }
                        assert!(matches!(
                            {
                                let (ids, mut tables) = unsafe { c.routing(capacity) };
                                tables.build(ids, layout.top_k, unsafe { c.join_bank().layer(0) }, loaded)
                            },
                            Err(Error::Invalid)
                        ));
                        unsafe { c.host_pointer(HostBuffer::RouteIds).cast::<i32>().write(layout.experts as i32); }
                        assert!(matches!(
                            {
                                let (ids, mut tables) = unsafe { c.routing(capacity) };
                                tables.build(ids, layout.top_k, unsafe { c.join_bank().layer(0) }, loaded)
                            },
                            Err(Error::Invalid)
                        ));
                        unsafe { c.host_pointer(HostBuffer::RouteIds).cast::<i32>().write(0); }
                    }

                    let (seen, tables) =
                        unsafe { c.routing(capacity) };
                    assert_eq!(seen, &keys);
                    assert_eq!(tables.slots.len(), keys.len());
                    let filler = Filler::new();
                    let rows = (0..capacity as usize * crate::flash::ple::HEADS).map(|index| [0, index as u32]).collect::<std::vec::Vec<_>>();
                    let mut output = vec![0.; rows.len() * crate::flash::ple::HEAD_DIM];
                    unsafe { filler.start_prompt_inputs(&rows, &mut output) }
                            .unwrap();
                    unsafe { filler.finish_prompt_inputs() }.unwrap();
                    drop(c);
                    owner.retire(arena);
                    owner.retire(host);
                    unsafe { dealloc(cpu, allocation) };
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
