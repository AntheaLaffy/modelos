use super::record as read;
use modelos_core::{Error, Result};
// SPDX-License-Identifier: MIT
use core::mem::size_of;
#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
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
    nv_module: u32,
    nv_asm: u32,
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
#[derive(Clone, Copy, Default)]
struct NativeHeader {
    count: u32,
    offset: u32,
    device_class: u32,
    reserved: u32,
}
/// Original native_mmvq_il_rows_for result. Zero selects the plain kernel;
/// it is distinct from a missing Image binding.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptNativeMmvq {
    pub kind: u32,
    pub columns: u32,
    pub outputs: u32,
    pub warp_rows: u32,
}
pub struct Prompt<'a> {
    data: &'a [u8],
    header: Header,
    weights: super::weights::Weights<'a>,
    native: NativeHeader,
}
fn parse(data: &[u8]) -> Result<Prompt<'_>> {
    let h: Header = read(data, 0)?;
    if h.magic != *b"MOSPRM01"
        || !matches!((h.version, h.header), (5, 96) | (6, 112))
        || h.bytes != data.len() as u64
        || h.modules < 2
        || h.kernels == 0
        || h.mmq == 0
        || h.quantize == 0
        || h.chunk == 0
        || h.flags & !1 != 0
        || h.nv_module >= h.modules
        || h.nv_asm >= h.modules
        || h.nv_module == h.nv_asm
    {
        return Err(Error::Invalid);
    }
    let native: NativeHeader = if h.version == 6 {
        let extension: NativeHeader = read(data, size_of::<Header>() as u64)?;
        if extension.device_class == 0 || extension.reserved != 0 {
            return Err(Error::Invalid);
        }
        extension
    } else {
        NativeHeader::default()
    };
    let tables = [
        (h.module_at, h.modules, 16u64),
        (h.entry_at, h.kernels, 8),
        (h.mmq_at, h.mmq, 40),
        (h.quantize_at, h.quantize, 8),
    ];
    let mut cursor = u64::from(h.header);
    for (at, count, stride) in tables {
        if u64::from(at) != cursor {
            return Err(Error::Invalid);
        }
        cursor = cursor
            .checked_add(u64::from(count) * stride)
            .ok_or(Error::Invalid)?;
    }
    if h.version == 6 {
        if u64::from(native.offset) != cursor {
            return Err(Error::Invalid);
        }
        cursor = cursor
            .checked_add(u64::from(native.count) * size_of::<PromptNativeMmvq>() as u64)
            .ok_or(Error::Invalid)?;
    }
    if cursor != u64::from(h.names)
        || cursor > h.weights
        || h.weights > u64::from(h.payload)
        || h.weights & 7 != 0
        || h.weight_bytes != u64::from(h.payload) - h.weights
        || h.weight_bytes == 0
        || h.payload as usize > data.len()
        || h.payload & 7 != 0
    {
        return Err(Error::Invalid);
    }
    let present = |index: u32| -> Result<bool> {
        if index >= h.kernels {
            return Err(Error::Invalid);
        }
        let e: Entry = read(data, u64::from(h.entry_at) + u64::from(index) * 8)?;
        Ok(e.module != u32::MAX)
    };
    for k in 0..h.kernels {
        let e: Entry = read(data, u64::from(h.entry_at) + u64::from(k) * 8)?;
        if e.module == u32::MAX {
            if e.name != 0 {
                return Err(Error::Invalid);
            }
            continue;
        }
        if e.module >= h.modules || u64::from(e.name) != cursor || cursor >= h.weights {
            return Err(Error::Invalid);
        }
        let bytes = &data[cursor as usize..h.weights as usize];
        let n = bytes.iter().position(|&b| b == 0).ok_or(Error::Invalid)?;
        if n == 0 || !bytes[..n].iter().all(|&b| b.is_ascii() && b != 0) {
            return Err(Error::Invalid);
        }
        cursor += n as u64 + 1;
    }
    let padding = &data[cursor as usize..h.weights as usize];
    if padding.len() >= 8 || padding.iter().any(|&b| b != 0) {
        return Err(Error::Invalid);
    }
    let weights = super::weights::parse(&data[h.weights as usize..h.payload as usize])?;
    for n in 0..h.mmq {
        let row: PromptMmq = read(data, u64::from(h.mmq_at) + u64::from(n) * 40)?;
        if row.j == 0
            || row.i == 0
            || row.threads == 0
            || row.threads > 1024
            || row.fallback > 1
            || row.stream_k > 1
            || row.layout >= h.quantize
            || !present(row.kernel)?
            || !present(row.fixup)?
        {
            return Err(Error::Invalid);
        }
    }
    for n in 0..h.quantize {
        let row: [u32; 2] = read(data, u64::from(h.quantize_at) + u64::from(n) * 8)?;
        for k in row {
            if k != h.kernels && !present(k)? {
                return Err(Error::Invalid);
            }
        }
    }
    for n in 0..native.count {
        let row: PromptNativeMmvq = read(data, u64::from(native.offset) + u64::from(n) * 16)?;
        if !(1..=8).contains(&row.columns)
            || row.outputs == 0
            || !matches!(row.warp_rows, 0 | 1 | 2 | 4)
        {
            return Err(Error::Invalid);
        }
    }
    cursor = u64::from(h.payload);
    for n in 0..h.modules {
        let m: PromptModule = read(data, u64::from(h.module_at) + u64::from(n) * 16)?;
        if m.offset != cursor || m.bytes == 0 {
            return Err(Error::Invalid);
        }
        let end = cursor.checked_add(m.bytes).ok_or(Error::Invalid)?;
        cursor = end.checked_add(7).ok_or(Error::Invalid)? & !7;
        if cursor > h.bytes || data[end as usize..cursor as usize].iter().any(|&b| b != 0) {
            return Err(Error::Invalid);
        }
    }
    if cursor != h.bytes {
        return Err(Error::Invalid);
    }
    Ok(Prompt {
        data,
        header: h,
        weights,
        native,
    })
}
impl<'a> Prompt<'a> {
    #[cfg(test)]
    pub(crate) fn test_with_chunk(mut self, chunk: u32) -> Self {
        self.header.chunk = chunk;
        self
    }
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        parse(data)
    }
    pub fn modules(&self) -> u32 {
        self.header.modules
    }
    pub fn kernels(&self) -> u32 {
        self.header.kernels
    }
    pub fn mmq_rows(&self) -> u32 {
        self.header.mmq
    }
    pub fn quantize_rows(&self) -> u32 {
        self.header.quantize
    }
    pub fn native_mmvq_device_class(&self) -> Option<u32> {
        (self.header.version == 6).then_some(self.native.device_class)
    }
    pub fn native_mmvq_rows(&self) -> u32 {
        self.native.count
    }
    pub fn native_mmvq(&self, index: u32) -> Result<PromptNativeMmvq> {
        if index >= self.native.count {
            return Err(Error::Invalid);
        }
        read(
            self.data,
            u64::from(self.native.offset) + u64::from(index) * 16,
        )
    }
    pub fn native_mmvq_for(&self, kind: u32, columns: u32, outputs: u32) -> Result<Option<u32>> {
        let mut found = None;
        for index in 0..self.native.count {
            let row = self.native_mmvq(index)?;
            if (row.kind, row.columns, row.outputs) == (kind, columns, outputs)
                && found.replace(row.warp_rows).is_some()
            {
                return Err(Error::Invalid);
            }
        }
        Ok(found)
    }
    pub fn chunk(&self) -> u32 {
        self.header.chunk
    }
    pub fn flags(&self) -> u32 {
        self.header.flags
    }
    pub fn symbol_modules(&self) -> (u32, u32) {
        (self.header.nv_module, self.header.nv_asm)
    }
    pub fn weights(&self) -> &super::weights::Weights<'a> {
        &self.weights
    }
    pub fn module_source(&self, index: u32) -> Result<PromptModule> {
        if index >= self.modules() {
            return Err(Error::Invalid);
        }
        read(
            self.data,
            u64::from(self.header.module_at) + u64::from(index) * 16,
        )
    }
    pub fn module(&self, index: u32) -> Result<&'a [u8]> {
        let m = self.module_source(index)?;
        let end = m.offset.checked_add(m.bytes).ok_or(Error::Invalid)?;
        self.data
            .get(
                usize::try_from(m.offset).map_err(|_| Error::Invalid)?
                    ..usize::try_from(end).map_err(|_| Error::Invalid)?,
            )
            .ok_or(Error::Invalid)
    }
    pub fn kernel(&self, index: u32) -> Result<Option<PromptEntry<'a>>> {
        if index >= self.kernels() {
            return Err(Error::Invalid);
        }
        let e: Entry = read(
            self.data,
            u64::from(self.header.entry_at) + u64::from(index) * 8,
        )?;
        if e.module == u32::MAX {
            return Ok(None);
        }
        let tail = self
            .data
            .get(e.name as usize..self.header.weights as usize)
            .ok_or(Error::Invalid)?;
        let n = tail.iter().position(|&b| b == 0).ok_or(Error::Invalid)?;
        let name = core::str::from_utf8(&tail[..n]).map_err(|_| Error::Invalid)?;
        Ok(Some(PromptEntry {
            module: e.module,
            name,
        }))
    }
    /// Find a declared entry by its original encoded identifier/signature.
    /// The caller supplies the same symbol key as the catalogue producer;
    /// the anonymous namespace's build identifier is not part of that key.
    pub fn kernel_role(&self, symbol: &str) -> Result<Option<u32>> {
        let mut found = None;
        for index in 0..self.kernels() {
            if let Some(entry) = self
                .kernel(index)?
                .filter(|entry| entry.name.contains(symbol))
            {
                if let Some(old) = found {
                    let prior = self.kernel(old)?.ok_or(Error::Invalid)?;
                    // Two vocabulary roles may name the very same original
                    // module/symbol. They are aliases, not different kernels.
                    if prior.module != entry.module || prior.name != entry.name {
                        return Err(Error::Invalid);
                    }
                } else {
                    found = Some(index);
                }
            }
        }
        Ok(found)
    }
    /// Resolve the original operator vocabulary from this Image's symbols.
    /// Catalogue row numbers are packaging facts, not operation identifiers.
    pub fn routing_roles(&self) -> Result<([u32; 7], u32)> {
        let symbols = [
            "12count_kernelE",
            "11scan_kernelE",
            "14map_ids_kernelE",
            "16res_patch_kernelE",
            "18gather_rows_kernelI5uint4E",
            "24copy_rows_strided_kernelE",
            "27copy_i32_from_mapped_kernelE",
            "12place_kernelE",
        ];
        let mut roles = [0; 8];
        for (slot, symbol) in symbols.iter().enumerate() {
            roles[slot] = self.kernel_role(symbol)?.ok_or(Error::Invalid)?;
        }
        Ok((roles[..7].try_into().map_err(|_| Error::Invalid)?, roles[7]))
    }
    pub fn mmq(&self, index: u32) -> Result<PromptMmq> {
        if index >= self.mmq_rows() {
            return Err(Error::Invalid);
        }
        read(
            self.data,
            u64::from(self.header.mmq_at) + u64::from(index) * 40,
        )
    }
    pub fn quantize(&self, index: u32) -> Result<[Option<u32>; 2]> {
        if index >= self.quantize_rows() {
            return Err(Error::Invalid);
        }
        let row: [u32; 2] = read(
            self.data,
            u64::from(self.header.quantize_at) + u64::from(index) * 8,
        )?;
        Ok(row.map(|k| if k == self.kernels() { None } else { Some(k) }))
    }
}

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
    fn native_row_storage_keeps_the_logical_prompt_budget() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(|| {
                let data = crate::flash::runtime::tests::physical_parts().unwrap();
                let mut model = Model::parse(&data).unwrap();
                for (chunk, capacity) in [(1, 8), (3, 8), (8, 8), (16, 16)] {
                    // Only this borrowed test descriptor changes. The installed
                    // Image, its configuration and its bytes remain untouched.
                    model.prompt.header.chunk = chunk;
                    assert_eq!(model.prompt().chunk(), chunk);
                    assert_eq!(model.execution_rows(), capacity);
                    let mut raw = vec![0; arch::GRAPH_BYTES];
                    let n = arch::prompt_pass(&model, &mut raw).unwrap();
                    let graph = Graph::parse(&raw[..n]).unwrap();
                    let layout = CompositionLayout::new(&model, &graph, 80, 512).unwrap();
                    assert_eq!(layout.rows, chunk);
                    assert_eq!(layout.capacity, capacity);
                    assert_eq!(
                        layout.host(HostBuffer::RouteIds).bytes,
                        u64::from(capacity) * u64::from(layout.top_k) * 4,
                    );
                    let g = model.prompt().weights().geometry().unwrap();
                    assert_eq!(
                        layout.host(HostBuffer::Input).bytes,
                        u64::from(capacity) * u64::from(g.n) * 4,
                    );
                    // Real charged CPU metadata initializes the existing Join
                    // seed for every physical row, independently of the budget.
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
                    let mut frame = unsafe {
                        CompositionFrame::initialize(
                            layout,
                            core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
                        )
                    }
                    .unwrap();
                    assert_eq!(frame.layout.capacity, capacity);
                    unsafe {
                        frame.bind_mapping(
                            MappedRange::new(&host, 0, layout.frame.size() as u64).unwrap(),
                        )
                    }
                    .unwrap();
                    let mut c = frame
                        .finish(
                            graph,
                            MappedRange::new(&arena, 0, layout.arena_bytes).unwrap(),
                        )
                        .unwrap();
                    let keys = vec![0; (capacity * layout.top_k) as usize];
                    unsafe { c.import_routes(capacity, &keys) };
                    let resident = vec![false; layout.experts as usize];
                    let policy = unsafe {
                        c.publish_join(0, capacity, &resident, &resident, 0, 0, &[])
                    }.unwrap();
                    assert_eq!(policy.table.strategy, Strategy::Probe);
                    for loaded in [false, true] {
                        if loaded {
                            let strategies = vec![Strategy::Resident as u32; layout.layers as usize];
                            let targets = vec![2u32; layout.layers as usize * layout.experts as usize];
                            unsafe { c.join_bank().publish(&strategies, &targets, layout.experts as usize) }.unwrap();
                        }
                        unsafe { c.host_pointer(HostBuffer::RouteIds).cast::<i32>().write(-1); }
                        assert!(matches!(
                            unsafe { c.publish_join(0, capacity, &resident, &resident, 0, 0, &[]) },
                            Err(Error::Invalid)
                        ));
                        unsafe { c.host_pointer(HostBuffer::RouteIds).cast::<i32>().write(layout.experts as i32); }
                        assert!(matches!(
                            unsafe { c.publish_join(0, capacity, &resident, &resident, 0, 0, &[]) },
                            Err(Error::Invalid)
                        ));
                        unsafe { c.host_pointer(HostBuffer::RouteIds).cast::<i32>().write(0); }
                    }

                    let (seen, tables) =
                        unsafe { c.routing(capacity, layout.top_k, layout.experts) }.unwrap();
                    assert_eq!(seen, &keys);
                    assert_eq!(tables.slots.len(), keys.len());
                    let filler = Filler::new();
                    let rows = vec![0; capacity as usize * crate::flash::ple::HEADS];
                    let mut output = vec![0.; rows.len() * crate::flash::ple::HEAD_DIM];
                    let source =
                        unsafe { filler.prepare_prompt_inputs(&model, &rows, output.as_mut_ptr()) }
                            .unwrap();
                    unsafe { filler.abandon_prompt_source(source) }.unwrap();
                    let oversized = vec![0; (capacity as usize + 1) * crate::flash::ple::HEADS];
                    assert!(matches!(
                        unsafe {
                            filler.prepare_prompt_inputs(&model, &oversized, output.as_mut_ptr())
                        },
                        Err(Error::Invalid)
                    ));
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
