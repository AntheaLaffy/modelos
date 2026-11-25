// SPDX-License-Identifier: MIT
//! KV access observations belong to the same Object and placement version.
//! Caller charges one row per observed KV Object; these rows are policy data,
//! not a cache, placement table or independent allocator.
use crate::memory::{Error, Kind, Object, ObjectId, Result};
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccessCounts {
    pub notifications: u64,
    pub accesses: u64,
    pub subregions: u32,
}
pub struct KvUsage {
    object: ObjectId,
    version: u64,
    epoch: u64,
    counts: AccessCounts,
}
impl KvUsage {
    pub fn new(object: Object) -> Result<Self> {
        if object.kind != Kind::KvBlock {
            return Err(Error::Invalid);
        }
        Ok(Self {
            object: object.id,
            version: object.version,
            epoch: 0,
            counts: AccessCounts::default(),
        })
    }
    pub fn object(&self) -> ObjectId {
        self.object
    }
    pub fn version(&self) -> u64 {
        self.version
    }
    pub fn counts(&self) -> AccessCounts {
        self.counts
    }
    pub fn record(&mut self, object: Object, accesses: u16, subregions: u32) -> Result<()> {
        if object.kind != Kind::KvBlock {
            return Err(Error::Invalid);
        }
        if object.id != self.object || object.version != self.version {
            return Err(Error::Stale);
        }
        self.counts.notifications = self.counts.notifications.saturating_add(1);
        self.counts.accesses = self.counts.accesses.saturating_add(accesses as u64);
        self.counts.subregions |= subregions;
        Ok(())
    }
    /// Start a fresh observation interval for this exact currently published
    /// Object. A relocation advances its version; late old events stay stale.
    pub fn reset(&mut self, object: Object) -> Result<AccessCounts> {
        if object.id != self.object || object.kind != Kind::KvBlock {
            return Err(Error::Stale);
        }
        self.version = object.version;
        self.epoch = 0;
        Ok(core::mem::take(&mut self.counts))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Location, Tier};
    #[test]
    fn observations_cannot_cross_object_or_placement_versions() {
        let object = Object {
            id: ObjectId {
                namespace: 7,
                slot: 0,
                generation: 1,
            },
            kind: Kind::KvBlock,
            bytes: 4096,
            location: Location {
                tier: Tier::Ram,
                address: 0x2000,
            },
            version: 4,
        };
        let mut usage = KvUsage::new(object).unwrap();
        usage.record(object, 17, 5).unwrap();
        let mut stale = object;
        stale.version += 1;
        assert_eq!(usage.record(stale, 123, 2), Err(Error::Stale));
        assert_eq!(
            usage.counts(),
            AccessCounts {
                notifications: 1,
                accesses: 17,
                subregions: 5
            }
        );
        assert_eq!(usage.reset(stale).unwrap().accesses, 17);
        usage.record(stale, 11, 2).unwrap();
        assert_eq!(usage.counts().accesses, 11);
        stale.id.generation += 1;
        assert_eq!(usage.reset(stale), Err(Error::Stale));
    }
}

/// Sampling metadata over the same domain's KV mappings. A version change
/// invalidates attribution; only the original clear/drain owner can re-arm it.
pub struct Epoch {
    version: u64,
    armed: Option<u64>,
}
impl Epoch {
    pub const fn new() -> Self {
        Self {
            version: 1,
            armed: None,
        }
    }
    pub fn version(&self) -> Option<u64> {
        (self.version != 0).then_some(self.version)
    }
    pub fn active(&self) -> bool {
        self.version != 0 && self.armed == Some(self.version)
    }
    pub fn invalidate(&mut self) {
        if self.version != 0 {
            self.version = self.version.checked_add(1).unwrap_or(0);
        }
        self.armed = None;
    }
    /// # Safety
    /// Original counter clear and notification disable/drain/reset fenced for
    /// this exact version; no mapping change or old-generation writer escaped.
    pub unsafe fn arm(&mut self, version: u64) -> bool {
        if self.version == 0 || self.version != version {
            return false;
        }
        self.armed = Some(version);
        true
    }
}

#[cfg(test)]
#[test]
fn a_clear_for_an_old_kv_mapping_epoch_cannot_rearm_attribution() {
    let mut epoch = Epoch::new();
    let first = epoch.version().unwrap();
    assert!(!epoch.active());
    epoch.invalidate();
    assert!(!unsafe { epoch.arm(first) });
    assert!(!epoch.active());
    let current = epoch.version().unwrap();
    assert!(unsafe { epoch.arm(current) });
    assert!(epoch.active());
    epoch.invalidate();
    assert!(!epoch.active());
    epoch.version = u64::MAX;
    epoch.invalidate();
    epoch.invalidate();
    assert_eq!(epoch.version(), None);
    assert!(!unsafe { epoch.arm(0) });
}

/// Read-only policy input for one exact KV Object/placement version. These
/// are sums of reported counter values in this sampling epoch, not a count
/// of every memory access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub object: ObjectId,
    pub version: u64,
    pub epoch: u64,
    pub counts: AccessCounts,
}
/// Consume one sample against an actual retained KV Mapping and canonical
/// Object pin. There is no source acquisition, placement or policy choice.
/// # Safety
/// Same channel/PDB and actual active clear/drain epoch as access::attribute;
/// all mapping owners stay retained through the enclosing owner callback.
pub unsafe fn observe<const O: usize, const R: usize>(
    memory: &crate::memory::ObjectMemory<O, R>,
    usage: &mut Option<KvUsage>,
    mapping: &crate::gpu::page_tables::Mapping,
    event: crate::gpu::access::Event,
    binding: &crate::gpu::fault::Binding,
    granule: u64,
    epoch: u64,
) -> Result<Option<Usage>> {
    if epoch == 0 {
        return Ok(None);
    }
    let Some(observation) = crate::gpu::access::attribute(event, binding, granule, &[mapping])?
    else {
        return Ok(None);
    };
    let object = memory.pinned(mapping.owner())?;
    if object.kind != Kind::KvBlock {
        return Ok(None);
    }
    if usage.as_ref().is_none_or(|old| {
        old.object() != object.id || old.version() != object.version || old.epoch != epoch
    }) {
        let mut interval = KvUsage::new(object)?;
        interval.epoch = epoch;
        *usage = Some(interval);
    }
    let usage = usage.as_mut().unwrap();
    usage.record(object, observation.count(), observation.subregions())?;
    Ok(Some(Usage {
        object: usage.object(),
        version: usage.version(),
        epoch,
        counts: usage.counts(),
    }))
}

/// A model-declared state view in its selected bank's original Mapping.
/// The backing Object may also contain weights or other state; its Kind is
/// unchanged. This view grants neither initialization nor source ownership.
pub struct StateView<'a> {
    pub range: crate::image::BoundRange<'a>,
    pub bank: u32,
    pub role: u32,
    pub layer: u32,
    /// This model's charged row, if it retains a complete per-view table.
    /// A legacy caller can keep its single observation row instead.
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
    pub epoch: u64,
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
/// policy borrows its read-only value between Steps.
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
/// their exact Object version and epoch and never grant current ownership.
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
/// same retained channel/PDB and active clear/drain epoch as `observe`.
pub unsafe fn observe_state<const O: usize, const R: usize>(
    memory: &crate::memory::ObjectMemory<O, R>,
    usage: &mut Option<StateUsage>,
    view: &StateView<'_>,
    event: crate::gpu::access::Event,
    binding: &crate::gpu::fault::Binding,
    granule: u64,
    epoch: u64,
) -> Result<Option<StateUsage>> {
    if epoch == 0 {
        return Ok(None);
    }
    let Some((start, end)) = crate::gpu::access::sampled(event, binding, granule)? else {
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
    let run = core::iter::once(view.range.mapping()).chain(view.range.more().iter().copied());
    for (index, mapping) in run.enumerate() {
        let at = mapping.virtual_address();
        let stop = at.checked_add(mapping.bytes()).ok_or(Error::Invalid)?;
        if end <= at || stop <= start {
            continue;
        }
        let part = parts.get_mut(index).ok_or(Error::Invalid)?;
        let object = memory.pinned(mapping.owner())?;
        let (from, to) = (first.max(at), (first + bytes).min(stop));
        let offset = mapping
            .object_offset()
            .checked_add(from - at)
            .ok_or(Error::Invalid)?;
        if offset >= object.bytes || to - from > object.bytes - offset {
            return Err(Error::Invalid);
        }
        covered += end.min(stop) - start.max(at);
        *part = Some(StateUsage {
            object: object.id,
            version: object.version,
            epoch,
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
