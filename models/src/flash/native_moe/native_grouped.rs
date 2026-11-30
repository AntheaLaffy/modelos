// SPDX-License-Identifier: MIT
//! Borrowed original grouped tables and fenced blobs; no placement or upload.
use super::*;
use crate::flash::{expert::ExpertBlob, program::Call, Model};

#[derive(Clone, Copy)]
pub struct GroupTables<'a> {
    pub(crate) pointers: MappedRange<'a>,
    pub(crate) starts: MappedRange<'a>,
    pub(crate) counts: MappedRange<'a>,
    pub(crate) tokens: MappedRange<'a>,
    pub(crate) destinations: MappedRange<'a>,
}
/// The existing owner publishes these device-produced tables and retains the
/// actual Expert assignments. This declaration adds no publication operation.
pub struct PublishedGroups<'plan, 'a, 'image> {
    model: &'a Model<'image>,
    layer: u32,
    rows: u32,
    capacity: u32,
    blobs: &'plan [ExpertBlob<'a, 'image>],
    tables: GroupTables<'a>,
}
impl<'plan, 'a, 'image> PublishedGroups<'plan, 'a, 'image> {
    pub(crate) fn layer(&self) -> u32 {
        self.layer
    }
    pub(crate) fn rows(&self) -> u32 {
        self.rows
    }
    pub(crate) fn blobs(&self) -> &[ExpertBlob<'a, 'image>] {
        self.blobs
    }
    /// # Safety
    /// The owner's existing publication orders all table writers before these
    /// readers. The count is in 0..=capacity; starts are monotone within
    /// 0..=rows*10 (a PCIe subset may start later). Every group pointer names a
    /// retained blob below;
    /// tokens are below rows and distinct destinations below rows*10. Tables
    /// and assignments stay immutable until every reader drains, including
    /// cancellation/error. This does not infer readiness from Image residency.
    pub(crate) unsafe fn after_publication(
        model: &'a Model<'image>,
        layer: u32,
        rows: u32,
        capacity: u32,
        blobs: &'plan [ExpertBlob<'a, 'image>],
        tables: GroupTables<'a>,
    ) -> Result<Self> {
        router_key(rows)?;
        let g = model
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        if (g.experts, g.top_k) != (512, 10) {
            return Err(Error::Unsupported);
        }
        if capacity == 0 || capacity > model.experts().experts() || blobs.is_empty() {
            return Err(Error::Invalid);
        }
        for blob in blobs {
            if !blob.belongs_to(model, layer) {
                return Err(Error::Invalid);
            }
        }
        ExpertLayout::from_format(&model.experts().format(layer).map_err(|_| Error::Invalid)?)?;
        let entries = u64::from(rows) * 10;
        let tables = GroupTables {
            pointers: view(tables.pointers, u64::from(capacity) * 8)?,
            starts: view(tables.starts, (u64::from(capacity) + 1) * 4)?,
            counts: view(tables.counts, 4)?,
            tokens: view(tables.tokens, entries * 4)?,
            destinations: view(tables.destinations, entries * 4)?,
        };
        if tables.pointers.address() & 7 != 0
            || [
                tables.starts,
                tables.counts,
                tables.tokens,
                tables.destinations,
            ]
            .iter()
            .any(|t| t.address() & 3 != 0)
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            model,
            layer,
            rows,
            capacity,
            blobs,
            tables,
        })
    }
}
pub struct GroupWork<'a> {
    pub(crate) mixed: MappedRange<'a>,
    pub(crate) hidden: MappedRange<'a>,
    pub(crate) output: MappedRange<'a>,
    /// Original launch declarations; no partition or tuning policy is chosen.
    pub(crate) grid_y: u32,
    pub(crate) staged: bool,
    pub(crate) sub16: bool,
}
impl<'image> Model<'image> {
    pub(in crate::flash) fn native_grouped_calls(
        &self,
        groups: &PublishedGroups<'_, '_, 'image>,
        work: &GroupWork<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if !core::ptr::eq(groups.model, self) || work.grid_y == 0 || work.grid_y > groups.capacity {
            return Err(Error::Invalid);
        }
        let f = self
            .experts()
            .format(groups.layer)
            .map_err(|_| Error::Invalid)?;
        let layout = ExpertLayout::from_format(&f)?;
        let gu = grouped_gu_key(layout.gu_type, work.staged)?;
        let down = grouped_down_key(layout.down_type, work.sub16)?;
        let role = |key| {
            self.prompt()
                .kernel_role(key)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Missing)
        };
        let gu_role = role(gu)?;
        let down_role = role(down)?;
        let mixed = view(
            work.mixed,
            crate::flash::native_mmvq::q8_bytes(f.n, groups.rows)?,
        )?;
        let hidden = view(
            work.hidden,
            crate::flash::native_mmvq::q8_bytes(f.ff, groups.rows)? * 10,
        )?;
        let output = view(
            work.output,
            u64::from(groups.rows) * 10 * u64::from(f.n) * 4,
        )?;
        if (mixed.address() | hidden.address()) & 3 != 0 || output.address() & 3 != 0 {
            return Err(Error::Invalid);
        }
        let t = groups.tables;
        let reads = [
            t.pointers,
            t.starts,
            t.counts,
            t.tokens,
            t.destinations,
            mixed,
        ];
        super::super::mmq::aliases(&reads, &[hidden, output], private, operands)?;
        for blob in groups.blobs {
            super::super::mmq::aliases(
                &[view(blob.data(), f.bytes)?],
                &[hidden, output],
                private,
                operands,
            )?;
        }
        let args = Grouped {
            pointers: t.pointers.address(),
            starts: t.starts.address(),
            counts: t.counts.address(),
            entries: t.tokens.address(),
            input: mixed.address(),
            layout,
            output: hidden.address(),
        };
        sink(
            args.parameters()
                .0
                .call_with(gu_role, [f.ff / 32, work.grid_y, 1], [512, 1, 1], 0),
        )?;
        let args = Grouped {
            entries: t.destinations.address(),
            input: hidden.address(),
            output: output.address(),
            ..args
        };
        let down_rows = if work.sub16 {
            if f.down_type == 20 {
                32
            } else {
                16
            }
        } else {
            8
        };
        sink(args.parameters().0.call_with(
            down_role,
            [f.n.div_ceil(down_rows), work.grid_y, 1],
            [256, 1, 1],
            0,
        ))
    }
}
