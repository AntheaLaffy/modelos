// SPDX-License-Identifier: MIT
//! Fresh state in the activation's KV/metadata Objects. No allocation or post.
use super::{Qsa, Schema, WireQ8};
use crate::flash::{Model, WeightGeometry};
use core::{alloc::Layout, cell::UnsafeCell, mem::size_of};
use modelos_core::{memory::state::transfer::MappedRange, Error, Result};

const ZERO_BYTES: usize = 2 << 20;
#[derive(Clone, Copy, Default)]
struct Span {
    at: usize,
    bytes: usize,
}
fn array<T>(n: u64) -> Result<Layout> {
    Layout::array::<T>(usize::try_from(n).map_err(|_| Error::Capacity)?)
        .map_err(|_| Error::Capacity)
}
fn product(parts: &[u64]) -> Result<u64> {
    parts
        .iter()
        .try_fold(1u64, |n, v| n.checked_mul(*v).ok_or(Error::Capacity))
}
fn append(layout: &mut Layout, part: Layout) -> Result<Span> {
    let (next, at) = layout.extend(part).map_err(|_| Error::Capacity)?;
    *layout = next;
    Ok(Span {
        at,
        bytes: part.size(),
    })
}
fn aligned(bytes: u64, align: usize) -> Result<Layout> {
    Layout::from_size_align(usize::try_from(bytes).map_err(|_| Error::Capacity)?, align)
        .map(|l| l.pad_to_align())
        .map_err(|_| Error::Capacity)
}
#[derive(Clone, Copy)]
struct Pool {
    layout: Layout,
    fields: [Span; 8],
}
impl Pool {
    fn new(g: WeightGeometry, cells: u32, pooled: u32, block: u32) -> Result<Self> {
        let rows = product(&[u64::from(cells), u64::from(g.kv_heads)])?;
        let mut layout = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        let mut fields = [Span::default(); 8];
        // Original Q8 cache: two code arrays and two group64 F16 scale arrays.
        for (field, part) in fields.iter_mut().zip([
            array::<u8>(product(&[rows, u64::from(g.head_dim)])?)?,
            array::<u8>(product(&[rows, u64::from(g.head_dim)])?)?,
            array::<u16>(product(&[rows, u64::from(g.head_dim / 64)])?)?,
            array::<u16>(product(&[rows, u64::from(g.head_dim / 64)])?)?,
            array::<f32>(if pooled == 0 {
                0
            } else {
                product(&[u64::from(block - 1), u64::from(g.idx_dim)])?
            })?,
            array::<f32>(if pooled == 0 { 0 } else { u64::from(g.idx_dim) })?,
            array::<f32>(product(&[u64::from(pooled), u64::from(g.idx_dim)])?)?,
            array::<i32>(u64::from(pooled != 0))?,
        ]) {
            *field = append(
                &mut layout,
                part.align_to(256).map_err(|_| Error::Capacity)?,
            )?;
        }
        Ok(Self {
            layout: layout.pad_to_align(),
            fields,
        })
    }
}

#[derive(Clone, Copy)]
pub struct StateLayout {
    pub device: Layout,
    pub metadata: Layout,
    pub context: u32,
    pub banks: u32,
    bank_bytes: usize,
    table_stride: usize,
    map_bytes: usize,
    pages: u32,
    page_size: u32,
    qsa: u32,
    gdn_layers: u32,
    gdn_layer_bytes: u64,
    index_block: u32,
    pooled: u32,
    geometry: WeightGeometry,
    gdn: Span,
    ple: Span,
    main: Span,
    draft: Span,
    main_pool: Pool,
    draft_pool: Option<Pool>,
    schema: Span,
    rows: Span,
    tables: Span,
    zero: Span,
    record: Span,
    rotary: Span,
    rotary_config: Option<crate::flash::weights::Rotary>,
    qsa_at: usize,
    positional_at: usize,
    maps_at: usize,
}
impl StateLayout {
    pub fn running_space(&self) -> Result<(u32, u64)> {
        let count = self
            .qsa
            .checked_mul(3)
            .and_then(|n| n.checked_add(2))
            .ok_or(Error::Capacity)?;
        let per = self.main_pool.fields[4]
            .bytes
            .checked_add(self.main_pool.fields[5].bytes)
            .and_then(|n| n.checked_add(self.main_pool.fields[7].bytes))
            .ok_or(Error::Capacity)?;
        let bytes = self
            .gdn
            .bytes
            .checked_add(self.ple.bytes)
            .and_then(|n| {
                per.checked_mul(self.qsa as usize)
                    .and_then(|m| n.checked_add(m))
            })
            .ok_or(Error::Capacity)?;
        Ok((count, bytes as u64))
    }
    pub fn access_count(&self) -> Result<usize> {
        (self.qsa as usize)
            .checked_mul(9)
            .and_then(|n| n.checked_add(self.gdn_layers as usize))
            .and_then(|n| n.checked_add(1 + 5 * usize::from(self.draft_pool.is_some())))
            .ok_or(Error::Capacity)
    }
    pub fn for_model(model: &Model<'_>) -> Result<Self> {
        let mut layout = Self::new_with_draft(
            model.prompt().weights().geometry()?,
            u32::try_from(model.image().description().context).map_err(|_| Error::Capacity)?,
            model.live().slots.count,
            u32::try_from(model.live().shape[6]).map_err(|_| Error::Capacity)?,
            u32::try_from(model.live().shape[8]).map_err(|_| Error::Capacity)?,
            model.composed_draft_declared()?,
        )?;
        if let Some(tables) = model.prompt().weights().rotary_table() {
            let config = model.prompt().weights().state()?.rotary;
            if u64::from(config.max_pos) != model.image().description().context {
                return Err(Error::Invalid);
            }
            layout.rotary = append(
                &mut layout.metadata,
                array::<u8>(tables.len() as u64)?
                    .align_to(256)
                    .map_err(|_| Error::Capacity)?,
            )?;
            layout.rotary_config = Some(config);
            layout.metadata = layout.metadata.pad_to_align();
        }
        Ok(layout)
    }
    /// Original fully resident INT8 pools. Geometry is an Image declaration,
    /// not a captured extent or a guess from two pointers.
    pub fn new(
        g: WeightGeometry,
        context: u32,
        banks: u32,
        block: u32,
        page_size: u32,
    ) -> Result<Self> {
        Self::new_with_draft(g, context, banks, block, page_size, true)
    }
    /// The drafter's dense KV belongs only to a configured MTP path. Main
    /// QSA/running state and the original enabled layout remain identical.
    pub fn new_with_draft(
        g: WeightGeometry,
        context: u32,
        banks: u32,
        block: u32,
        page_size: u32,
        draft: bool,
    ) -> Result<Self> {
        if context == 0
            || banks == 0
            || banks as usize > crate::flash::runtime::MAX_REQUESTS
            || block < 2
            || page_size == 0
            || g.attention_interval < 2
            || g.head_dim == 0
            || g.head_dim % 64 != 0
        {
            return Err(Error::Invalid);
        }
        let qsa = g.layers / g.attention_interval;
        let gdn_layers = g.layers.checked_sub(qsa).ok_or(Error::Invalid)?;
        if qsa == 0 || gdn_layers == 0 {
            return Err(Error::Invalid);
        }
        let pages = context.div_ceil(page_size);
        if pages > i32::MAX as u32 {
            return Err(Error::Capacity);
        }
        let cells = pages.checked_mul(page_size).ok_or(Error::Capacity)?;
        let pooled = (context / block).checked_add(2).ok_or(Error::Capacity)?;
        let recurrent = product(&[u64::from(g.s), u64::from(g.hv), u64::from(g.s)])?;
        let channels = product(&[2, u64::from(g.hk), u64::from(g.s)])?
            .checked_add(u64::from(g.zv))
            .ok_or(Error::Capacity)?;
        let history = product(&[
            channels,
            u64::from(g.conv.checked_sub(1).ok_or(Error::Invalid)?),
        ])?;
        let floats = recurrent.checked_add(history).ok_or(Error::Capacity)?;
        let gdn_layer_bytes = array::<f32>(floats)?.size() as u64;
        let main_pool = Pool::new(g, cells, pooled, block)?;
        let draft_pool = draft.then(|| Pool::new(g, cells, 0, block)).transpose()?;
        let positional_count = u64::from(qsa) + u64::from(draft);
        let mut bank = Layout::from_size_align(0, 4096).map_err(|_| Error::Capacity)?;
        let gdn = append(
            &mut bank,
            array::<f32>(product(&[floats, u64::from(gdn_layers)])?)?,
        )?;
        let ple = append(
            &mut bank,
            array::<f32>(product(&[9, u64::from(g.n), u64::from(g.hc)])?)?
                .align_to(256)
                .map_err(|_| Error::Capacity)?,
        )?;
        let main = append(
            &mut bank,
            aligned(
                product(&[main_pool.layout.size() as u64, u64::from(qsa)])?,
                256,
            )?,
        )?;
        let draft = if let Some(pool) = draft_pool {
            append(&mut bank, pool.layout)?
        } else {
            Span::default()
        };
        let bank_bytes = bank.pad_to_align().size();
        let device = aligned(product(&[bank_bytes as u64, u64::from(banks)])?, 4096)?;
        let map_bytes = array::<i32>(product(&[u64::from(pages), positional_count])?)?.size();
        let table_stride = aligned(map_bytes as u64, 4096)?.size();
        let mut schema_layout = Layout::new::<Schema>();
        let qsa_at = append(&mut schema_layout, array::<Qsa>(u64::from(qsa))?)?.at;
        let positional_at = append(&mut schema_layout, array::<WireQ8>(positional_count)?)?.at;
        let maps_at = append(&mut schema_layout, array::<i32>((map_bytes / 4) as u64)?)?.at;
        let mut metadata = Layout::from_size_align(0, 4096).map_err(|_| Error::Capacity)?;
        let schema = append(&mut metadata, schema_layout.pad_to_align())?;
        let rows = append(
            &mut metadata,
            array::<u64>(product(&[2, u64::from(banks) + 1])?)?,
        )?;
        let record = append(&mut metadata, Layout::new::<StateFrame<'static>>())?;
        let tables = append(
            &mut metadata,
            aligned(product(&[table_stride as u64, u64::from(banks)])?, 4096)?,
        )?;
        let zero = append(&mut metadata, aligned(ZERO_BYTES as u64, 4096)?)?;
        let metadata = metadata.pad_to_align();
        if schema.bytes > u32::MAX as usize {
            return Err(Error::Capacity);
        }
        Ok(Self {
            device,
            metadata,
            context,
            banks,
            bank_bytes,
            table_stride,
            map_bytes,
            pages,
            page_size,
            qsa,
            gdn_layers,
            gdn_layer_bytes,
            index_block: block,
            pooled,
            geometry: g,
            gdn,
            ple,
            main,
            draft,
            main_pool,
            draft_pool,
            schema,
            rows,
            tables,
            zero,
            record,
            rotary: Span::default(),
            rotary_config: None,
            qsa_at,
            positional_at,
            maps_at,
        })
    }
    /// # Safety
    /// CPU/source are the same exclusive charged coherent metadata allocation;
    /// all three actual Mappings have completed their MMU fences. Retain these
    /// Objects and exclude writers through every model/state/Step reader.
    /// This initializes CPU declarations only. The owner must fence reset_copies
    /// before creating a logical initialized Version or using any device table.
    pub unsafe fn bind<'a>(
        self,
        source: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
    ) -> Result<StateFrame<'a>> {
        self.bind_with_rotary(source, cpu, destination, kv, &[])
    }
    /// # Safety
    /// Same exclusive Mapping/CPU ownership and fence requirements as bind.
    /// `rotary` is the exact immutable Image table used to charge this layout.
    pub unsafe fn bind_with_rotary<'a>(
        self,
        source: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
        rotary: &[u8],
    ) -> Result<StateFrame<'a>> {
        if rotary.len() != self.rotary.bytes
            || cpu.len() != self.metadata.size()
            || source.bytes() != cpu.len() as u64
            || destination.bytes() < cpu.len() as u64
            || kv.bytes() < self.device.size() as u64
            || cpu.as_ptr() as usize % self.metadata.align() != 0
            || modelos_core::gpu::program::overlap(source, destination)
            || modelos_core::gpu::program::overlap(source, kv)
            || modelos_core::gpu::program::overlap(destination, kv)
        {
            return Err(Error::Invalid);
        }
        let p = cpu.as_ptr().cast::<u8>().cast_mut();
        core::ptr::write_bytes(p, 0, cpu.len());
        core::ptr::copy_nonoverlapping(rotary.as_ptr(), p.add(self.rotary.at), rotary.len());
        let schema = p.add(self.schema.at);
        schema.cast::<Schema>().write(Schema {
            magic: *b"MOSCKPT1",
            version: 2,
            header_bytes: size_of::<Schema>() as u32,
            context: u64::from(self.context),
            gdn: kv.address() + self.gdn.at as u64,
            gdn_layer_bytes: self.gdn_layer_bytes,
            ple: kv.address() + self.ple.at as u64,
            ple_bytes: self.ple.bytes as u64,
            gdn_layers: self.gdn_layers,
            qsa_count: self.qsa,
            index_width: self.geometry.idx_dim,
            index_block: self.index_block,
            qsa_offset: self.qsa_at as u32,
            positional_count: self.qsa + u32::from(self.draft_pool.is_some()),
            positional_offset: self.positional_at as u32,
            page_map_bytes: self.map_bytes as u32,
            page_map_offset: self.maps_at as u32,
            bytes: self.schema.bytes as u32,
        });
        let maps = schema.add(self.maps_at).cast::<i32>();
        for layer in 0..self.qsa + u32::from(self.draft_pool.is_some()) {
            let (pool, at) = if layer == self.qsa {
                (self.draft_pool.ok_or(Error::State)?, self.draft.at)
            } else {
                (
                    self.main_pool,
                    self.main.at + layer as usize * self.main_pool.layout.size(),
                )
            };
            let address = |field: usize| {
                if pool.fields[field].bytes == 0 {
                    0
                } else {
                    kv.address() + (at + pool.fields[field].at) as u64
                }
            };
            if layer < self.qsa {
                schema
                    .add(self.qsa_at)
                    .cast::<Qsa>()
                    .add(layer as usize)
                    .write(Qsa {
                        tail: address(4),
                        dead: address(5),
                        block_position: address(7),
                        pooled: address(6),
                        max_cells: self.context,
                        pooled_rows: self.pooled,
                    });
            }
            let map_offset = layer as usize * self.pages as usize * 4;
            schema
                .add(self.positional_at)
                .cast::<WireQ8>()
                .add(layer as usize)
                .write(WireQ8 {
                    key: address(0),
                    value: address(1),
                    key_scale: address(2),
                    value_scale: address(3),
                    pooled: address(6),
                    page_map_offset: (self.maps_at + map_offset) as u32,
                    logical_pages: self.pages,
                    physical_slots: self.pages,
                    page_size: self.page_size,
                    kv_heads: self.geometry.kv_heads,
                    head_dim: self.geometry.head_dim,
                    index_width: if layer == self.qsa {
                        0
                    } else {
                        self.geometry.idx_dim
                    },
                    index_block: if layer == self.qsa {
                        0
                    } else {
                        self.index_block
                    },
                    pooled_rows: if layer == self.qsa { 0 } else { self.pooled },
                    layer,
                    page_table_va: destination.address() + (self.tables.at + map_offset) as u64,
                });
            // Fresh fully resident pool: this is its declared initialization,
            // never an identity map inferred from an old capture.
            for page in 0..self.pages {
                maps.add(layer as usize * self.pages as usize + page as usize)
                    .write(page as i32);
            }
        }
        let rows = p.add(self.rows.at).cast::<u64>();
        for (row, (bytes, base, stride)) in [
            (self.bank_bytes, kv.address(), self.bank_bytes),
            (
                self.table_stride,
                destination.address() + self.tables.at as u64,
                self.table_stride,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let offset = row * (self.banks as usize + 1);
            rows.add(offset).write(bytes as u64);
            for bank in 0..self.banks {
                rows.add(offset + 1 + bank as usize)
                    .write(base + u64::from(bank) * stride as u64);
            }
        }
        let frame = StateFrame {
            layout: self,
            source,
            cpu,
            destination,
            kv,
        };
        super::qsa_layer(frame.schema(), 0)?;
        if self.draft_pool.is_some() {
            super::draft_pool(frame.schema())?;
        }
        frame.bank(0)?;
        p.add(self.record.at).cast::<StateFrame<'a>>().write(frame);
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        Ok(frame)
    }
}
#[derive(Clone, Copy)]
pub struct StateFrame<'a> {
    layout: StateLayout,
    source: MappedRange<'a>,
    cpu: &'a [UnsafeCell<u8>],
    destination: MappedRange<'a>,
    kv: MappedRange<'a>,
}
impl<'a> StateFrame<'a> {
    pub(crate) fn record(&self) -> *const () {
        unsafe {
            self.cpu
                .as_ptr()
                .cast::<u8>()
                .add(self.layout.record.at)
                .cast()
        }
    }
    pub fn rotary(&self) -> Option<crate::flash::weights::Rotary> {
        self.layout.rotary_config.map(|mut config| {
            config.cos = self.destination.address() + self.layout.rotary.at as u64;
            config.sin = config.cos + (self.layout.rotary.bytes / 2) as u64;
            config
        })
    }
    pub fn layout(&self) -> StateLayout {
        self.layout
    }
    pub fn schema(&self) -> &'a [u8] {
        unsafe {
            core::slice::from_raw_parts(
                self.cpu.as_ptr().cast::<u8>().add(self.layout.schema.at),
                self.layout.schema.bytes,
            )
        }
    }
    pub fn bank(&self, bank: u32) -> Result<modelos_core::memory::Bank<'a>> {
        let bytes = unsafe {
            core::slice::from_raw_parts(
                self.cpu.as_ptr().cast::<u8>().add(self.layout.rows.at),
                self.layout.rows.bytes,
            )
        };
        modelos_core::memory::Bank::new(bytes, self.layout.banks, bank).map_err(|_| Error::Invalid)
    }
    /// Copy records only. The existing Program/Step must post, drain and fence.
    pub fn reset_copies(&self, bank: u32, out: &mut [(u64, u64, u64)]) -> Result<usize> {
        if bank >= self.layout.banks {
            return Err(Error::Invalid);
        }
        if out.len() < self.reset_copy_count() {
            return Err(Error::Capacity);
        }
        self.reset_copies_from(bank, 0, out)
    }
    pub fn reset_copy_count(&self) -> usize {
        self.layout.bank_bytes.div_ceil(ZERO_BYTES) + 1 + usize::from(self.layout.rotary.bytes != 0)
    }
    /// One bounded prefix of the original reset recipe, in its original order.
    /// The caller requests the next prefix only after this prefix's real fence.
    pub fn reset_copies_from(
        &self,
        bank: u32,
        first: usize,
        out: &mut [(u64, u64, u64)],
    ) -> Result<usize> {
        if bank >= self.layout.banks {
            return Err(Error::Invalid);
        }
        let n = self.layout.bank_bytes.div_ceil(ZERO_BYTES);
        let total = self.reset_copy_count();
        if first > total {
            return Err(Error::Invalid);
        }
        if first < total && out.is_empty() {
            return Err(Error::Capacity);
        }
        let count = out.len().min(total - first);
        for (index, copy) in (first..total).zip(&mut out[..count]) {
            *copy = if index < n {
                let at = index * ZERO_BYTES;
                (
                    self.source.address() + self.layout.zero.at as u64,
                    self.kv.address() + (bank as usize * self.layout.bank_bytes + at) as u64,
                    (self.layout.bank_bytes - at).min(ZERO_BYTES) as u64,
                )
            } else if index == n {
                (
                    self.source.address() + (self.layout.schema.at + self.layout.maps_at) as u64,
                    self.destination.address()
                        + (self.layout.tables.at + bank as usize * self.layout.table_stride) as u64,
                    self.layout.map_bytes as u64,
                )
            } else {
                (
                    self.source.address() + self.layout.rotary.at as u64,
                    self.destination.address() + self.layout.rotary.at as u64,
                    self.layout.rotary.bytes as u64,
                )
            };
        }
        Ok(count)
    }
}
impl Model<'_> {
    pub(crate) fn rotary(&self) -> Result<crate::flash::weights::Rotary> {
        if let Some(config) = self.native_state().and_then(|s| s.rotary()) {
            return Ok(config);
        }
        if self.prompt().weights().rotary_table().is_some() {
            return Err(Error::State);
        }
        Ok(self.prompt().weights().state()?.rotary)
    }
}

#[cfg(test)]
#[path = "allocation_tests.rs"]
mod tests;
