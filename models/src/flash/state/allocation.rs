// SPDX-License-Identifier: MIT
//! Fresh state in the activation's KV/metadata Objects. No allocation or post.
use modelos_core::gpu::program::CopyOperands;
use super::{Qsa, Shape, WireQ8};
use crate::flash::{Model, WeightGeometry};
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{memory::state::transfer::MappedRange, Error, Result};

pub(crate) const ZERO_BYTES: usize = 2 << 20;
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub bytes: u64,
}
pub(crate) fn array<T>(n: u64) -> Result<Layout> {
    Layout::array::<T>(usize::try_from(n).map_err(|_| Error::Capacity)?)
        .map_err(|_| Error::Capacity)
}
fn product(parts: &[u64]) -> Result<u64> {
    parts
        .iter()
        .try_fold(1u64, |n, v| n.checked_mul(*v).ok_or(Error::Capacity))
}
pub(crate) fn append(layout: &mut Layout, part: Layout) -> Result<Span> {
    let (next, offset) = layout.extend(part).map_err(|_| Error::Capacity)?;
    *layout = next;
    Ok(Span {
        offset: offset as u64,
        bytes: part.size() as u64,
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
    resets: Span,
    rotary: Span,
    rotary_config: Option<crate::flash::weights::Rotary>,
    qsa_at: usize,
    positional_at: usize,
    maps_at: usize,
}
impl StateLayout {
    // Append produces Q8/scales and pooled rows before their readers. Reset
    // initializes recurrence, history and index tail/dead/position only.
    fn zero_spans(&self) -> impl Iterator<Item = Span> + Clone + '_ {
        core::iter::once(Span { offset: 0, bytes: self.main.offset }).chain((0..self.qsa).flat_map(|layer| {
            let base = self.main.offset + u64::from(layer) * self.main_pool.layout.size() as u64;
            let f = &self.main_pool.fields;
            [(f[4].offset, f[6].offset - f[4].offset), (f[7].offset, f[7].bytes)]
                .map(move |(offset, bytes)| Span { offset: base + offset, bytes })
        }))
    }
    pub(crate) fn reset_count(&self) -> usize {
        self.zero_spans().map(|span| span.bytes.div_ceil(ZERO_BYTES as u64) as usize).sum::<usize>()
            + 1 + usize::from(self.rotary.bytes != 0)
    }

    pub fn demand_tail(&self) -> Option<modelos_core::gpu::page_tables::demand::KvTail> {
        use modelos_core::gpu::page_tables::demand::{KvTail, KV_CHUNK};
        let spans = (0..self.banks).flat_map(|bank| self.zero_spans().map(move |span| {
            modelos_core::memory::Range {
                address: u64::from(bank) * self.bank_bytes as u64 + span.offset,
                bytes: span.bytes,
            }
        }));
        let mut chunk = KV_CHUNK;
        loop {
            let tail = KvTail::from_heads(self.device.size() as u64, spans.clone(), chunk)?;
            if tail.extents() <= (modelos_core::memory::state::layout::TAIL_WORDS * 64)
                .min(modelos_core::platform::objects::OBJECTS) as u64 {
                return Some(tail);
            }
            chunk *= 2;
        }
    }

    pub fn access_count(&self) -> usize {
        self.qsa as usize * 9 + self.gdn_layers as usize
            + 1 + 5 * usize::from(self.draft_pool.is_some())
    }
    pub fn for_model(model: &Model<'_>) -> Result<Self> {
        let mut layout = Self::new_with_draft(
            model.prompt().weights().geometry(),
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
        let mut schema_layout = Layout::from_size_align(0, 8).map_err(|_| Error::Capacity)?;
        let qsa_at = append(&mut schema_layout, array::<Qsa>(u64::from(qsa))?)?.offset as usize;
        let positional_at = append(&mut schema_layout, array::<WireQ8>(positional_count)?)?.offset as usize;
        let maps_at = append(&mut schema_layout, array::<i32>((map_bytes / 4) as u64)?)?.offset as usize;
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
        if schema.bytes > u64::from(u32::MAX) {
            return Err(Error::Capacity);
        }
        let mut state = Self {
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
            resets: Span::default(),
            rotary: Span::default(),
            rotary_config: None,
            qsa_at,
            positional_at,
            maps_at,
        };
        // One extra descriptor per bank for the optional admitted rotary table.
        let copies = (state.reset_count() + 1) as u64 * u64::from(banks);
        state.resets = append(&mut state.metadata, array::<CopyOperands>(copies)?)?;
        state.metadata = state.metadata.pad_to_align();
        Ok(state)
    }
    /// # Safety
    /// CPU/source are the same exclusive charged coherent metadata allocation,
    /// with this layout's metadata size and alignment. Destination and KV cover
    /// this layout's metadata and device allocations. All three actual Mappings
    /// have completed their MMU fences. Retain these Objects and exclude writers
    /// through every model/state/Step reader.
    /// This initializes CPU declarations only. The owner must fence reset_copies
    /// before creating a logical initialized Version or using any device table.
    /// `rotary` is the exact immutable Image table used to charge this layout.
    pub unsafe fn bind_with_rotary<'a>(
        self,
        source: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
        rotary: &[u8],
    ) -> Result<StateFrame<'a>> {
        let p = cpu.as_ptr().cast::<u8>().cast_mut();
        core::ptr::write_bytes(p, 0, cpu.len());
        core::ptr::copy_nonoverlapping(rotary.as_ptr(), p.add(self.rotary.offset as usize), rotary.len());
        let schema = p.add(self.schema.offset as usize);
        let maps = schema.add(self.maps_at).cast::<i32>();
        for layer in 0..self.qsa + u32::from(self.draft_pool.is_some()) {
            let (pool, at) = if layer == self.qsa {
                (self.draft_pool.ok_or(Error::State)?, self.draft.offset)
            } else {
                (
                    self.main_pool,
                    self.main.offset + u64::from(layer) * self.main_pool.layout.size() as u64,
                )
            };
            let address = |field: usize| {
                if pool.fields[field].bytes == 0 {
                    0
                } else {
                    kv.address() + at + pool.fields[field].offset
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
                    page_table_va: destination.address() + self.tables.offset + map_offset as u64,
                });
            // Fresh fully resident pool: this is its declared initialization,
            // never an identity map inferred from an old capture.
            for page in 0..self.pages {
                maps.add(layer as usize * self.pages as usize + page as usize)
                    .write(page as i32);
            }
        }
        let rows = p.add(self.rows.offset as usize).cast::<u64>();
        for (row, (bytes, base, stride)) in [
            (self.bank_bytes, kv.address(), self.bank_bytes),
            (
                self.table_stride,
                destination.address() + self.tables.offset,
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
        let resets = p.add(self.resets.offset as usize).cast::<CopyOperands>();
        for bank in 0..self.banks {
            let base = kv.address() + bank as u64 * self.bank_bytes as u64;
            let zeros = self.zero_spans().flat_map(|span| (0..span.bytes).step_by(ZERO_BYTES).map(move |at| CopyOperands {
                source: source.address() + self.zero.offset,
                destination: base + span.offset + at,
                bytes: (span.bytes - at).min(ZERO_BYTES as u64) as u32,
            }));
            let maps = CopyOperands {
                source: source.address() + self.schema.offset + self.maps_at as u64,
                destination: destination.address() + self.tables.offset + u64::from(bank) * self.table_stride as u64,
                bytes: self.map_bytes as u32,
            };
            let rotary = (self.rotary.bytes != 0).then_some(CopyOperands {
                source: source.address() + self.rotary.offset,
                destination: destination.address() + self.rotary.offset,
                bytes: u32::try_from(self.rotary.bytes).map_err(|_| Error::Capacity)?,
            });
            for (index, copy) in zeros.chain(core::iter::once(maps)).chain(rotary).enumerate() {
                resets.add(bank as usize * self.reset_count() + index).write(copy);
            }
        }
        let frame = StateFrame {
            shape: Shape {
                gdn: kv.address() + self.gdn.offset,
                gdn_layer_bytes: self.gdn_layer_bytes,
                ple: kv.address() + self.ple.offset,
                ple_bytes: self.ple.bytes,
                gdn_layers: self.gdn_layers,
                qsa_layers: self.qsa,
                index_width: self.geometry.idx_dim,
                index_block: self.index_block,
                qsa: core::slice::from_raw_parts(
                    schema.add(self.qsa_at).cast::<Qsa>(), self.qsa as usize,
                ),
                context: u64::from(self.context),
                positional: core::slice::from_raw_parts(
                    schema.add(self.positional_at).cast::<WireQ8>(),
                    self.qsa as usize + usize::from(self.draft_pool.is_some()),
                ),
                raw: core::slice::from_raw_parts(schema, self.schema.bytes as usize),
            },
            record: p.add(self.record.offset as usize).cast(),
            rotary: self.rotary_config.map(|mut config| {
                config.cos = destination.address() + self.rotary.offset;
                config.sin = config.cos + self.rotary.bytes / 2;
                config
            }),
            resets: core::slice::from_raw_parts(p.add(self.resets.offset as usize).cast(), self.reset_count() * self.banks as usize),
            banks: self.banks,
            bank: modelos_core::memory::Bank::new(
                core::slice::from_raw_parts(rows.cast::<u8>(), self.rows.bytes as usize), self.banks, 0,
            ).map_err(|_| Error::Invalid)?,
        };
        p.add(self.record.offset as usize).cast::<StateFrame<'a>>().write(frame);
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        Ok(frame)
    }
}
#[derive(Clone, Copy)]
pub struct StateFrame<'a> {
    pub(crate) shape: Shape<'a>,
    pub(crate) bank: modelos_core::memory::Bank<'a>,
    pub(crate) resets: &'a [CopyOperands],
    pub(crate) banks: u32,
    pub(crate) record: *const (),
    pub(crate) rotary: Option<crate::flash::weights::Rotary>,
}
impl<'a> StateFrame<'a> {
    pub fn shape(&self) -> &Shape<'a> { &self.shape }
    /// Both producers bind their complete reset descriptors before any Step.
    pub fn reset(&self, bank: u32) -> impl Iterator<Item = Result<CopyOperands>> + '_ {
        let n = self.resets.len() / self.banks as usize;
        self.resets[bank as usize * n..][..n].iter().copied().map(Ok)
    }
}
impl Model<'_> {
    pub(crate) fn rotary(&self) -> Result<crate::flash::weights::Rotary> {
        if let Some(config) = self.native_state().and_then(|s| s.rotary) {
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
