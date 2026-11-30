// SPDX-License-Identifier: MIT
//! Borrowed E-9 rows in the activation's existing charged storage. No new
//! allocator, submit loop, tensor discovery or model-owned composer.
use super::*;
use crate::flash::{arch, mtp, vocabulary};
use modelos_core::{model::graph::Places, Work};
#[cfg(test)]
#[path = "composition_draft_tests.rs"]
mod tests;

/// One prompt chunk's E-9 resources. The final Expert work has released
/// StreamRing/Fixup; the prompt's raw residual stays in its distinct buffer.
pub struct DraftRound<'a> {
    graph: Graph<'a>,
    arena: MappedRange<'a>,
    original: Work,
    first: u32,
    capacity: u32,
    row_bytes: u64,
    tokens: MappedRange<'a>,
    token_cpu: *const i32,
    residual: MappedRange<'a>,
    bounds: MappedRange<'a>,
    bounds_cpu: *mut i32,
    work_cpu: *mut Work,
    fixup: MappedRange<'a>,
    batches: core::iter::Chain<core::option::IntoIter<mtp::Batch>, mtp::Batches>,
    hc: u32,
}

/// Recording metadata for one exact batch. Its graph and Work reside in the
/// charged coherent frame, not on the recording caller's stack. The caller
/// supplies Image-declared, retained tensor views in mtp::tensor order.
pub struct DraftBatch<'a> {
    pub graph: Graph<'a>,
    pub arena: MappedRange<'a>,
    pub work: &'a [Work],
    pub segments: u32,
    tensors: [MappedRange<'a>; 10],
    ports: [MappedRange<'a>; 4],
}
impl<'a> DraftBatch<'a> {
    /// Use the same OS graph composer and retained Program as every other
    /// phase. This borrows Work/ports from the charged frame; temporary
    /// graph/planning structures need not outlive recording.
    #[allow(clippy::too_many_arguments)]
    pub fn compile<'image>(
        &self,
        model: &'a Model<'image>,
        bank: &'a modelos_core::image::BankBinding<'a>,
        registry: crate::flash::program::Registry<'a>,
        storage: modelos_core::gpu::program::Storage<'a>,
        key: modelos_core::gpu::execution::Key,
        operands: &'a [&'a Mapping],
    ) -> modelos_core::gpu::Result<crate::flash::program::Program<'a, 'image>> {
        model.compile_graph(
            &self.graph,
            0..1,
            self.segments,
            self.work[0].count,
            self.arena.address(),
            self,
            &[],
            &[],
            crate::flash::vocabulary::StateBanks::One(bank),
            None,
            registry,
            storage,
            key,
            self.work,
            self.work,
            operands,
            &[],
            crate::flash::vocabulary::MtpRows::all(self.work[0].count),
        )
    }
}
impl Places for DraftBatch<'_> {
    fn weight(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        let r = self.tensors.get(role as usize).ok_or(Error::Invalid)?;
        Ok((r.address(), r.bytes()))
    }
    fn state(&self, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        let i = match role {
            vocabulary::MTP_NEXT_TOKENS => 0,
            vocabulary::MTP_RESIDUAL => 1,
            vocabulary::MTP_BOUNDS => 2,
            vocabulary::MTP_MMQ_FIXUP => 3,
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
    /// The preceding prompt, Expert source and compute readers have drained.
    /// prompt_inputs prepared next-token records for exactly original's
    /// position/count. Keep those records, raw residual and these mappings
    /// unchanged until this round drains, including cancel/recovery. No
    /// other use of StreamRing/Fixup or MtpBatch may overlap that lifetime.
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
        let mut batches = mtp::Batches::for_composition(
            &g,
            original.count,
            original.position,
            first_needed,
            region.bytes(),
            ring,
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
        let output = core::slice::from_raw_parts_mut(cpu, arch::GRAPH_BYTES);
        let used = arch::draft_kv(model, capacity, self.layout().units, options, output)?;
        let graph = Graph::parse(core::slice::from_raw_parts(cpu, used))?;
        let mut offsets = [0; MAX_BUFFERS];
        let graph_bytes = graph.layout(capacity, &mut offsets)?;
        if graph_bytes > region.bytes() {
            return Err(Error::Capacity);
        }
        let row_bytes = bytes(&[u64::from(g.n), u64::from(g.hc), 4])?;
        let work_offset = arch::GRAPH_BYTES as u64;
        let bounds_offset = work_offset + core::mem::size_of::<Work>() as u64;
        Ok(Some(DraftRound {
            graph,
            arena: subrange(region, 0, graph_bytes)?,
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
            residual: self.buffer(arch::buffer::RESIDUAL, original.count)?,
            bounds: subrange(self.host(HostBuffer::MtpBatch)?, bounds_offset, 16)?,
            bounds_cpu: cpu.add(bounds_offset as usize).cast(),
            work_cpu: cpu.add(work_offset as usize).cast(),
            fixup: self.device(DeviceBuffer::Fixup)?,
            batches: Some(first).into_iter().chain(batches),
            hc: g.hc,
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
    /// batch came from this iterator, in order. Every preceding E-9 Program
    /// has drained before reusing its Work/bounds/workspace. Tensor views
    /// describe the Image's ten E-9 tensors with their declared types and
    /// shapes; all backing and MMU bindings stay retained through drainage.
    pub unsafe fn prepare(
        &self,
        batch: mtp::Batch,
        tensors: [MappedRange<'a>; 10],
    ) -> Result<DraftBatch<'a>> {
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
        self.work_cpu.write(work);
        core::slice::from_raw_parts_mut(self.bounds_cpu, 4).copy_from_slice(&[0, rows, 0, streams]);
        Ok(DraftBatch {
            graph: self.graph,
            arena: self.arena,
            work: core::slice::from_raw_parts(self.work_cpu, 1),
            segments: (1 << arch::segment::MTP)
                | if batch.first == self.first {
                    1 << arch::segment::MTP_SETUP
                } else {
                    0
                },
            tensors,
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
                self.bounds,
                self.fixup,
            ],
        })
    }
}
