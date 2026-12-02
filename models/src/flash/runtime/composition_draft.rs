// SPDX-License-Identifier: MIT
//! Borrowed E-9 rows in the activation's existing charged storage. No new
//! allocator, submit loop, tensor discovery or model-owned composer.
use super::*;
use crate::flash::{arch, mtp, vocabulary};
use modelos_core::{model::graph::Places, Work};
#[cfg(test)]
#[path = "composition_draft_tests.rs"]
mod tests;

/// One prompt chunk's E-9 resources. Program order reuses StreamRing/Fixup
/// after the final Expert work; the raw residual stays in its distinct buffer.
#[derive(Clone)]
pub struct DraftRound<'a> {
    arena: MappedRange<'a>,
    original: Work,
    pub(in crate::flash::runtime) first: u32,
    capacity: u32,
    row_bytes: u64,
    tokens: MappedRange<'a>,
    token_cpu: *const i32,
    residual: MappedRange<'a>,
    bounds: MappedRange<'a>,
    bounds_cpu: *mut i32,
    work_cpu: *mut Work,
    records: MappedRange<'a>,
    records_cpu: *mut i32,
    heads: u32,
    fixup: MappedRange<'a>,
    batches: core::iter::Chain<core::option::IntoIter<mtp::Batch>, mtp::Batches>,
    hc: u32,
    options: mtp::Options,
}

/// One batch's row data and retained operand mappings. The Work stays in the
/// charged frame; graph lowering and tensor resolution happen only at recording.
pub struct DraftBatch<'a, 'image> {
    model: &'a Model<'image>,
    operands: &'a [&'a Mapping],
    pub arena: MappedRange<'a>,
    pub work: &'a [Work],
    pub segments: u32,
    pub capacity: u32,
    facts: [[u8; 4]; 9],
    options: mtp::Options,
    ports: [MappedRange<'a>; 6],
}
impl DraftBatch<'_, '_> {
    /// Lower an E-9 shape only when its Program is first recorded. Replays
    /// prepare the Work/bounds/row tables and rebind the two COPY inputs.
    pub(in crate::flash::runtime) fn record_graph(&self) -> Result<Graph<'_>> {
        let graph = arch::draft_graph(self.model, self.options, true, &self.facts)?;
        let mut offsets = [0; MAX_BUFFERS];
        if graph.layout(self.capacity, &mut offsets)? > self.arena.bytes() {
            return Err(Error::Capacity);
        }
        Ok(graph)
    }
}
impl Places for DraftBatch<'_, '_> {
    fn weight(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        let tensor = self.model.draft_tensor(role, self.operands)?;
        Ok((tensor.address(), tensor.bytes()))
    }
    fn live(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        let i = match role {
            vocabulary::MTP_NEXT_TOKENS => 0,
            vocabulary::MTP_RESIDUAL => 1,
            vocabulary::MTP_BOUNDS => 2,
            vocabulary::MTP_MMQ_FIXUP => 3,
            vocabulary::NATIVE_WINDOW_POSITIONS => 4,
            vocabulary::NATIVE_WINDOW_STEPS => 5,
            _ => return Err(Error::Invalid),
        };
        let r = self.ports[i];
        Ok((r.address(), r.bytes()))
    }
}
impl Iterator for DraftRound<'_> {
    type Item = mtp::Batch;
    fn next(&mut self) -> Option<Self::Item> {
        self.batches.next()
    }
}
impl<'a> Composition<'a> {
    /// Prepare the source's E-9 batch geometry in already charged resources.
    /// Options/ring/tensors come from the Image's typed deployment data.
    /// This starts no source copy or GPU operation. Capacity follows the
    /// source's small-region fallback; None means every cell is unreachable.
    ///
    /// # Safety
    /// Previous Step readers drained. prompt_inputs prepared next-token
    /// records for exactly original's position/count. The same Program orders
    /// Expert work before E-9's StreamRing/Fixup reuse. Keep all row records,
    /// residuals and mappings pinned through the entire Step, including errors.
    pub unsafe fn draft_round(
        &self,
        model: &Model<'_>,
        original: Work,
        first_needed: u64,
        options: mtp::Options,
        ring: Option<(u32, u32)>,
    ) -> Result<Option<DraftRound<'a>>> {
        if original.count == 0 || original.count > self.layout().rows {
            return Err(Error::Invalid);
        }
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        // E-9 retains its original scratch capacity. The second interval
        // belongs to the streamed Expert copy, not a larger draft batch.
        let region = self.stream_ring(0)?;
        let mut batches = mtp::Batches::plan(
            &g,
            original.count,
            original.position,
            first_needed,
            region.bytes(),
            ring,
            true,
        )
        .map_err(|e| {
            if e == modelos_core::gpu::Error::Unsupported {
                Error::Capacity
            } else {
                Error::Invalid
            }
        })?;
        let capacity = batches.capacity();
        let Some(first) = batches.next() else {
            return Ok(None);
        };
        let cpu = self.host_pointer(HostBuffer::MtpBatch);
        let row_bytes = bytes(&[u64::from(g.n), u64::from(g.hc), 4]);
        let work_offset = core::mem::size_of::<super::super::PromptBody<'_>>() as u64;
        let bounds_offset = work_offset + core::mem::size_of::<Work>() as u64;
        Ok(Some(DraftRound {
            arena: region,
            original,
            first: first.first,
            capacity,
            row_bytes,
            tokens: subrange(
                self.host(HostBuffer::MtpRecords)?,
                0,
                u64::from(original.count) * 4,
            )?,
            token_cpu: self.host_pointer(HostBuffer::MtpRecords).cast(),
            // Residual is buffer zero, so its offset is always zero.
            residual: self.arena.sub(0, self.graph.buffer_bytes(arch::buffer::RESIDUAL, original.count)?)
                .map_err(|_| Error::Invalid)?,
            bounds: subrange(self.host(HostBuffer::MtpBatch)?, bounds_offset, self.host(HostBuffer::MtpBatch)?.bytes() - bounds_offset)?,
            bounds_cpu: cpu.add(bounds_offset as usize).cast(),
            work_cpu: cpu.add(work_offset as usize).cast(),
            records: self.host(HostBuffer::MtpRows)?,
            records_cpu: self.host_pointer(HostBuffer::MtpRows).cast(),
            heads: g.kv_heads,
            fixup: self.device(DeviceBuffer::Fixup)?,
            batches: Some(first).into_iter().chain(batches),
            hc: g.hc,
            options,
        }))
    }
}
impl<'a> DraftRound<'a> {
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    /// Prepare only the active cells. The fixed-capacity identity/arena are
    /// reused; a three-row tail never copies or appends the stale fourth row.
    ///
    /// # Safety
    /// batch came from this iterator. Its Work/bounds/records are disjoint
    /// from every other batch in this chunk. Previous Step readers drained;
    /// the model, mappings and row data stay retained through the whole Step.
    /// The Program orders consecutive batches' shared GPU scratch use.
    pub unsafe fn prepare<'image>(
        &self,
        batch: mtp::Batch,
        model: &'a Model<'image>,
        operands: &'a [&'a Mapping],
        units: u32,
    ) -> Result<DraftBatch<'a, 'image>> {
        let end = batch.first.checked_add(batch.rows).ok_or(Error::Capacity)?;
        if batch.rows == 0
            || batch.rows > self.capacity
            || batch.first < self.first
            || end > self.original.count
            || self.original.position.checked_add(batch.first) != Some(batch.position)
        {
            return Err(Error::Invalid);
        }
        let rows: i32 = batch.rows.try_into().map_err(|_| Error::Capacity)?;
        let streams: i32 = batch
            .rows
            .checked_mul(self.hc)
            .ok_or(Error::Capacity)?
            .try_into()
            .map_err(|_| Error::Capacity)?;
        let token: u32 = self
            .token_cpu
            .add(batch.first as usize)
            .read()
            .try_into()
            .map_err(|_| Error::Invalid)?;
        let work = Work {
            position: batch.position,
            count: batch.rows,
            token,
            ..self.original
        };
        let tokens = core::slice::from_raw_parts(self.token_cpu.add(batch.first as usize).cast::<u32>(), batch.rows as usize);
        let record_offset = u64::from(batch.first - self.first) * (u64::from(self.heads) + 5) * 4;
        let records = self.records.sub(record_offset, u64::from(batch.rows) * (u64::from(self.heads) + 5) * 4)
            .map_err(|_| Error::Invalid)?;
        vocabulary::write_mtp_records(
            core::slice::from_raw_parts_mut(self.records_cpu.cast::<u8>().add(record_offset as usize).cast(), batch.rows as usize * (self.heads as usize + 5)),
            tokens, batch.position, self.heads,
        ).map_err(|_| Error::Invalid)?;
        let index = ((batch.first - self.first) / self.capacity) as usize;
        let stride = core::mem::size_of::<Work>() + 16;
        let work_cpu = self.work_cpu.cast::<u8>().add(index * stride).cast::<Work>();
        let bounds_cpu = self.bounds_cpu.cast::<u8>().add(index * stride).cast::<i32>();
        work_cpu.write(work);
        core::slice::from_raw_parts_mut(bounds_cpu, 4).copy_from_slice(&[0, rows, 0, streams]);
        Ok(DraftBatch {
            facts: arch::draft_facts(model, self.capacity, units)?,
            options: self.options,
            arena: self.arena,
            work: core::slice::from_raw_parts(work_cpu, 1),
            capacity: self.capacity,
            segments: (1 << arch::segment::MTP)
                | if batch.first == self.first {
                    1 << arch::segment::MTP_SETUP
                } else {
                    0
                },
            model,
            operands,
            ports: [
                subrange(
                    self.tokens,
                    u64::from(batch.first) * 4,
                    u64::from(batch.rows) * 4,
                )?,
                subrange(
                    self.residual,
                    u64::from(batch.first) * self.row_bytes,
                    u64::from(batch.rows) * self.row_bytes,
                )?,
                subrange(self.bounds, (index * stride) as u64, 16)?,
                self.fixup,
                subrange(records, u64::from(batch.rows) * 20, u64::from(batch.rows) * u64::from(self.heads) * 4)?,
                subrange(records, u64::from(batch.rows) * 4, u64::from(batch.rows) * 16)?,
            ],
        })
    }
}
