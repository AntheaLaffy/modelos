// SPDX-License-Identifier: MIT
//! KV access observations belong to the same Object and placement version.
//! Caller charges one row per observed KV Object; these rows are policy data,
//! not a cache, placement table or independent allocator.
use crate::memory::{Error, Kind, ObjectId, Result};
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccessCounts {
    pub notifications: u64,
    pub accesses: u64,
    pub subregions: u32,
}
/// Read-only policy input for one exact KV Object/placement version. These
/// are sums of reported counter values since the Object was allocated, not a count
/// of every memory access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub object: ObjectId,
    pub version: u64,
    pub counts: AccessCounts,
}
/// Consume one sample against an actual retained KV Mapping and canonical
/// Object pin. There is no source acquisition, placement or policy choice.
/// # Safety
/// Same channel/PDB and active clear/drain as access::attribute, which the owner invalidates on a mapping change;
/// all mapping owners stay retained through the enclosing owner callback.
pub unsafe fn observe<const O: usize, const R: usize>(
    memory: &mut crate::memory::ObjectMemory<O, R>,
    mapping: &crate::gpu::page_tables::Mapping,
    event: crate::gpu::access::Event,
    binding: &crate::gpu::fault::Binding,
    granule: u64,
) -> Result<Option<Usage>> {
    let Some(observation) = crate::gpu::access::attribute(event, binding, granule, &[mapping])?
    else {
        return Ok(None);
    };
    let object = memory.get(mapping.owner().object())?;
    if object.kind != Kind::KvBlock {
        return Ok(None);
    }
    let at = memory.index(object.id)?;
    let counts = &mut memory.entries[at].counts;
    counts.notifications = counts.notifications.saturating_add(1);
    counts.accesses = counts.accesses.saturating_add(observation.count() as u64);
    counts.subregions |= observation.subregions();
    Ok(Some(Usage {
        object: object.id,
        version: object.version,
        counts: *counts,
    }))
}

/// A model-declared state view in its selected bank's original Mapping.
/// The backing Object may also contain weights or other state; its Kind is
/// unchanged. This view grants neither initialization nor source ownership.
pub struct StateView<'a> {
    pub range: crate::memory::state::transfer::MappedRange<'a>,
    pub bank: u32,
    pub role: u32,
    pub layer: u32,
    /// This model's charged row, if it retains a complete per-view table.
    /// Without one, the single observation row is used instead.
    pub counter: Option<&'a StateCounter>,
}
/// Read-only counters for an exact physical state view in a retained Object.
/// Offset is within that Object, not the canonical Image or selected GPU VA.
/// A view across a KV's extents has one interval an Object: `offset` and
/// `bytes` are the view's part in that Object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateUsage {
    pub object: ObjectId,
    pub version: u64,
    pub offset: u64,
    pub bytes: u64,
    pub bank: u32,
    pub role: u32,
    pub layer: u32,
    pub counts: AccessCounts,
}
/// The most Objects one state view runs through: a KV's extents.
const VIEW_OBJECTS: usize = crate::memory::state::kv::KV_EXTENTS;
/// One caller-charged counter row a view, with one entry for each Object the
/// view runs through, in VA order (a KV's extents; one entry for a view inside
/// one Mapping). Only the serialized attribution mechanism writes it; a
/// policy borrows its read-only value between Steps. A row lives in the
/// activation's composition and is rebuilt with it, so it ends with the Objects
/// it names, as an Object's own access counts do.
pub struct StateCounter([core::cell::Cell<Option<StateUsage>>; VIEW_OBJECTS]);
impl StateCounter {
    pub const fn new() -> Self {
        Self([const { core::cell::Cell::new(None) }; VIEW_OBJECTS])
    }
    /// The view's interval in each Object it was observed in, in VA order.
    pub fn rows(&self) -> impl Iterator<Item = StateUsage> + '_ {
        self.0.iter().filter_map(core::cell::Cell::get)
    }
}
/// Borrowed mechanism inputs. Rows with no sample remain None; old rows name
/// their exact Object version and never grant current ownership.
#[derive(Clone, Copy)]
pub struct StateCounters<'a> {
    rows: &'a [StateCounter],
}
impl<'a> StateCounters<'a> {
    pub fn new(rows: &'a [StateCounter]) -> Self {
        Self { rows }
    }
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    pub fn row(&self, index: usize) -> Option<&'a StateCounter> {
        self.rows.get(index)
    }
    pub fn observations(&self) -> impl Iterator<Item = StateUsage> + '_ {
        self.rows.iter().flat_map(|row| row.rows())
    }
}
/// Attribute only a complete granule within a model-declared state view.
/// Unlike native KV-pool accounting, this does not classify the entire
/// enclosing Tensor Object as KV. No mapping, allocation or policy changes.
/// A view across a KV's extents counts the granule toward each Object the
/// granule covers, in that Object's entry of the view's row; the result is
/// the last such Object's interval.
/// # Safety
/// The model supplied the actual state declaration and selected-bank binding;
/// same retained channel/PDB and active clear/drain as `observe`.
pub unsafe fn observe_state<const O: usize, const R: usize>(
    memory: &crate::memory::ObjectMemory<O, R>,
    usage: &mut Option<StateUsage>,
    view: &StateView<'_>,
    event: crate::gpu::access::Event,
    binding: &crate::gpu::fault::Binding,
    granule: u64,
) -> Result<Option<StateUsage>> {
    let Some((start, end)) = crate::gpu::access::sampled(event, binding, granule) else {
        return Ok(None);
    };
    let (first, bytes) = (view.range.address(), view.range.bytes());
    if start < first || start - first >= bytes || granule > bytes - (start - first) {
        return Ok(None);
    }
    // Each Object the granule covers and the view's part in it, all checked
    // before any row changes.
    let mut parts = [None; VIEW_OBJECTS];
    let mut covered = 0u64;
    let run = view.range.mappings();
    for (index, mapping) in run.enumerate() {
        let at = mapping.virtual_address();
        let stop = at + mapping.bytes();
        if end <= at || stop <= start {
            continue;
        }
        let part = parts.get_mut(index).ok_or(Error::Invalid)?;
        let object = memory.get(mapping.owner().object())?;
        let (from, to) = (first.max(at), (first + bytes).min(stop));
        let offset = mapping.object_offset() + (from - at);
        covered += end.min(stop) - start.max(at);
        *part = Some(StateUsage {
            object: object.id,
            version: object.version,
            offset,
            bytes: to - from,
            bank: view.bank,
            role: view.role,
            layer: view.layer,
            counts: AccessCounts::default(),
        });
    }
    if covered != granule {
        return Err(Error::Invalid);
    }
    let mut last = None;
    for (index, part) in parts.into_iter().enumerate() {
        let Some(mut next) = part else {
            continue;
        };
        let previous = match view.counter {
            Some(counter) => counter.0[index].get(),
            None => *usage,
        };
        if let Some(old) = previous {
            let mut identity = old;
            identity.counts = AccessCounts::default();
            if identity == next {
                next.counts = old.counts;
            }
        }
        next.counts.notifications = next.counts.notifications.saturating_add(1);
        next.counts.accesses = next.counts.accesses.saturating_add(u64::from(event.count));
        next.counts.subregions |= event.subregions;
        *usage = Some(next);
        if let Some(counter) = view.counter {
            counter.0[index].set(Some(next));
        }
        last = Some(next);
    }
    Ok(last)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(slot: u32, notifications: u64) -> StateUsage {
        StateUsage {
            object: ObjectId { namespace: 1, slot },
            version: 3,
            offset: 0,
            bytes: 4096,
            bank: 0,
            role: 0,
            layer: 0,
            counts: AccessCounts {
                notifications,
                accesses: 0,
                subregions: 0,
            },
        }
    }

    #[test]
    fn a_counter_row_lists_only_the_objects_that_were_observed_in_order() {
        let counter = StateCounter::new();
        assert_eq!(counter.rows().count(), 0);
        counter.0[2].set(Some(usage(7, 1)));
        counter.0[0].set(Some(usage(5, 2)));
        assert!(counter.rows().map(|row| row.object.slot).eq([5, 7]));
    }

    #[test]
    fn counters_expose_rows_by_index_and_flatten_every_observation() {
        let rows = [StateCounter::new(), StateCounter::new()];
        let counters = StateCounters::new(&rows);
        assert_eq!((counters.len(), counters.is_empty()), (2, false));
        assert!(StateCounters::new(&[]).is_empty());
        assert!(counters.row(2).is_none());
        assert_eq!(counters.observations().count(), 0);
        rows[0].0[0].set(Some(usage(1, 4)));
        rows[1].0[0].set(Some(usage(2, 5)));
        rows[1].0[1].set(Some(usage(3, 6)));
        assert!(counters.row(1).is_some());
        assert!(counters
            .observations()
            .map(|u| u.counts.notifications)
            .eq([4, 5, 6]));
    }
}
