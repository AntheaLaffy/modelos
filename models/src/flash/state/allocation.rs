// SPDX-License-Identifier: MIT
//! Fresh state in the activation's KV/metadata Objects. No allocation or post.
use super::Shape;
use crate::flash::Model;
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::gpu::program::{zero_copies, CopyOperands};
use modelos_core::{image::Initialization, memory::state::transfer::MappedRange, Error, Result};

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
pub(crate) fn append(layout: &mut Layout, part: Layout) -> Result<Span> {
    let (next, offset) = layout.extend(part).map_err(|_| Error::Capacity)?;
    *layout = next;
    Ok(Span {
        offset: offset as u64,
        bytes: part.size() as u64,
    })
}
/// Metadata addresses in an unplaced Image state declaration.
const METADATA: u64 = 1 << 63;
#[derive(Clone, Copy)]
pub struct StateLayout {
    pub device: Layout,
    pub metadata: Layout,
    pub metadata_device_bytes: u64,
    pub context: u32,
    pub banks: u32,
    shape: Span,
    rows: Span,
    zero: Span,
    record: Span,
    resets: Span,
    rotary: Span,
    payload: Span,
}
impl StateLayout {
    pub fn for_model(model: &Model<'_>) -> Result<Self> {
        let state = &model.state;
        let [bank_bytes, table_stride] = state.storage;
        let device = array::<u8>(
            bank_bytes
                .checked_mul(u64::from(state.banks))
                .ok_or(Error::Capacity)?,
        )?
        .align_to(4096)
        .map_err(|_| Error::Capacity)?;
        let mut metadata = array::<u8>(
            table_stride
                .checked_mul(u64::from(state.banks))
                .ok_or(Error::Capacity)?,
        )?
        .align_to(4096)
        .map_err(|_| Error::Capacity)?;
        let shape = append(
            &mut metadata,
            array::<u64>(state.shape.raw.len().div_ceil(8) as u64)?,
        )?;
        let rows = append(
            &mut metadata,
            array::<u64>(u64::from(state.bank.ranges()) * (u64::from(state.banks) + 1))?,
        )?;
        let zero = append(&mut metadata, array::<u8>(ZERO_BYTES as u64)?)?;
        let record = append(&mut metadata, Layout::new::<StateFrame<'static>>())?;
        let resets = append(
            &mut metadata,
            array::<CopyOperands>((model.reset_count * state.banks as usize) as u64)?,
        )?;
        let rotary = append(
            &mut metadata,
            array::<u8>(
                model
                    .prompt()
                    .weights()
                    .rotary_table()
                    .map_or(0, |r| r.len()) as u64,
            )?
            .align_to(256)
            .map_err(|_| Error::Capacity)?,
        )?;
        let payload = append(
            &mut metadata,
            array::<u8>(
                model
                    .initialization
                    .iter()
                    .filter(|c| matches!(c.source, Initialization::Payload(_)))
                    .map(|c| c.bytes)
                    .sum(),
            )?,
        )?;
        Ok(Self {
            device,
            metadata: metadata.pad_to_align(),
            metadata_device_bytes: if rotary.bytes == 0 {
                table_stride * u64::from(state.banks)
            } else {
                rotary.offset + rotary.bytes
            }
            .max(4096),
            context: u32::try_from(state.shape.context).map_err(|_| Error::Capacity)?,
            banks: state.banks,
            shape,
            rows,
            zero,
            record,
            resets,
            rotary,
            payload,
        })
    }
    pub fn demand_tail(
        &self,
        model: &Model<'_>,
    ) -> Option<modelos_core::gpu::page_tables::demand::KvTail> {
        use modelos_core::gpu::page_tables::demand::{KvTail, KV_CHUNK};
        if self.device.size() == 0 {
            return None;
        }
        let heads = (0..self.banks).flat_map(|bank| {
            (0..super::running_count(&model.state.shape)).map(move |index| {
                let region = super::running_region(&model.state.shape, 0, index);
                modelos_core::memory::Range {
                    address: model
                        .state
                        .bank
                        .select(bank)
                        .address(region.address)
                        .unwrap(),
                    bytes: region.bytes,
                }
            })
        });
        let mut chunk = KV_CHUNK;
        loop {
            let tail = KvTail::from_heads(self.device.size() as u64, heads.clone(), chunk)?;
            if tail.extents()
                <= (modelos_core::memory::state::layout::TAIL_WORDS * 64)
                    .min(modelos_core::platform::objects::OBJECTS) as u64
            {
                return Some(tail);
            }
            chunk *= 2;
        }
    }
    /// # Safety
    /// Zeroed exclusive charged metadata and fenced source/destination/KV mappings.
    /// Retain all Objects until every state and Program reader drains. This
    /// constructs declarations; reset COPY completion still precedes publication.
    pub unsafe fn bind_with_rotary<'a>(
        self,
        model: &Model<'a>,
        source: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
        rotary: &[u8],
    ) -> Result<StateFrame<'a>> {
        let declaration = &model.state;
        let relocate = |address: u64| {
            if declaration.storage[0] == 0 {
                address
            } else if address & METADATA != 0 {
                destination.address() + (address & !METADATA)
            } else {
                kv.address() + address
            }
        };
        let p = cpu.as_ptr().cast::<u8>().cast_mut();
        let raw = p.add(self.shape.offset as usize);
        core::ptr::copy_nonoverlapping(
            declaration.shape.raw.as_ptr(),
            raw,
            declaration.shape.raw.len(),
        );
        let original = declaration.shape;
        let qsa_at = original.qsa.as_ptr() as usize - original.raw.as_ptr() as usize;
        let positional_at =
            (original.positional.as_ptr() as usize).wrapping_sub(original.raw.as_ptr() as usize);
        let qsa = raw.add(qsa_at).cast::<super::Qsa>();
        for i in 0..original.qsa.len() {
            let q = &mut *qsa.add(i);
            q.tail = relocate(q.tail);
            q.dead = relocate(q.dead);
            q.block_position = relocate(q.block_position);
            q.pooled = relocate(q.pooled);
        }
        let positional = raw.wrapping_add(positional_at).cast::<super::WireQ8>();
        for i in 0..original.positional.len() {
            let q = &mut *positional.add(i);
            q.key = relocate(q.key);
            q.value = relocate(q.value);
            q.key_scale = relocate(q.key_scale);
            q.value_scale = relocate(q.value_scale);
            if q.pooled != 0 {
                q.pooled = relocate(q.pooled);
            }
            q.page_table_va = relocate(q.page_table_va);
        }
        let shape = Shape {
            gdn: relocate(original.gdn),
            ple: relocate(original.ple),
            qsa: core::slice::from_raw_parts(qsa, original.qsa.len()),
            positional: if original.positional.is_empty() {
                &[]
            } else {
                core::slice::from_raw_parts(positional, original.positional.len())
            },
            raw: core::slice::from_raw_parts(raw, original.raw.len()),
            ..original
        };
        let rows = p.add(self.rows.offset as usize).cast::<u64>();
        for range in 0..declaration.bank.ranges() {
            let (canonical, _, bytes) = declaration.bank.range(range);
            let at = range as usize * (self.banks as usize + 1);
            rows.add(at).write(bytes);
            for bank in 0..self.banks {
                rows.add(at + 1 + bank as usize)
                    .write(relocate(declaration.bank.select(bank).address(canonical)?));
            }
        }
        core::ptr::copy_nonoverlapping(
            rotary.as_ptr(),
            p.add(self.rotary.offset as usize),
            rotary.len(),
        );
        let resets = p.add(self.resets.offset as usize).cast::<CopyOperands>();
        for bank in 0..self.banks {
            let mut payload_at = self.payload.offset;
            let mut at = bank as usize * model.reset_count;
            for copy in &model.initialization {
                let source = match copy.source {
                    Initialization::Payload(offset) => {
                        if bank == 0 {
                            let data = model.image().data(offset, copy.bytes)?;
                            core::ptr::copy_nonoverlapping(
                                data.as_ptr(),
                                p.add(payload_at as usize),
                                data.len(),
                            );
                        }
                        let address = source.address() + payload_at;
                        payload_at += copy.bytes;
                        address
                    }
                    _ => source.address() + self.zero.offset,
                };
                let destination = relocate(declaration.bank.select(bank).address(copy.offset)?);
                let zero = copy.source == Initialization::Zero;
                for copy in zero_copies(source, destination, if zero { copy.bytes } else { 0 }, self.zero.bytes)
                    .chain((!zero).then_some(CopyOperands { source, destination, bytes: copy.bytes as u32 })) {
                    resets.add(at).write(copy);
                    at += 1;
                }
            }
            if !rotary.is_empty() {
                resets.add(at).write(CopyOperands {
                    source: source.address() + self.rotary.offset,
                    destination: destination.address() + self.rotary.offset,
                    bytes: u32::try_from(rotary.len()).map_err(|_| Error::Capacity)?,
                });
            }
        }
        let frame = StateFrame {
            shape,
            record: p.add(self.record.offset as usize).cast(),
            bank: modelos_core::image::bank_binding::Bank::new(
                core::slice::from_raw_parts(rows.cast(), self.rows.bytes as usize),
                self.banks,
                0,
            )?,
            resets: core::slice::from_raw_parts(resets, model.reset_count * self.banks as usize),
            banks: self.banks,
            storage: declaration.storage,
            rotary: (!rotary.is_empty())
                .then(|| {
                    model.prompt().weights().state().map(|mut state| {
                        state.rotary.cos = destination.address() + self.rotary.offset;
                        state.rotary.sin = state.rotary.cos + self.rotary.bytes / 2;
                        state.rotary
                    })
                })
                .transpose()?,
        };
        frame
            .record
            .cast_mut()
            .cast::<StateFrame<'a>>()
            .write(frame);
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        Ok(frame)
    }
}
#[derive(Clone, Copy)]
pub struct StateFrame<'a> {
    pub(crate) shape: Shape<'a>,
    pub(crate) bank: modelos_core::image::bank_binding::Bank<'a>,
    pub(crate) resets: &'a [CopyOperands],
    pub(crate) banks: u32,
    pub(crate) record: *const (),
    pub(crate) rotary: Option<crate::flash::weights::Rotary>,
    pub(crate) storage: [u64; 2],
}
impl<'a> StateFrame<'a> {
    pub fn shape(&self) -> &Shape<'a> {
        &self.shape
    }
    pub fn reset(&self, bank: u32) -> impl Iterator<Item = Result<CopyOperands>> + '_ {
        let n = self.resets.len() / self.banks as usize;
        self.resets[bank as usize * n..][..n]
            .iter()
            .copied()
            .map(Ok)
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
