// SPDX-License-Identifier: MIT
//! The actual post-bootstrap private GPU domain. Reuse original Memory,
//! AddressReservations, PageTables and MMU owners; no model facts, device code,
//! shadow allocator, copied PTEs or initialized-model grant is defined here.
use super::Restore;
use crate::{
    disk::BlockQueue,
    gpu::{
        bootstrap::{
            domain::Domain,
            execution::Owner,
            ports::{ArenaRam, Shared},
        },
        page_tables::{mmu::Mmu, Mapping, PageTables, PendingMap, Quiescent},
    },
    memory::{CoherentRam, MemoryRegion, self, AddressLease, AddressReservations, Kind, Location, ObjectId, Range, Tier},
    platform::objects,
};
use core::mem::{align_of, size_of};
type ActualMmu<'a> = Mmu<'a, ArenaRam<'a>, Shared<'a>>;
/// Keep one original VA ledger while avoiding retained small-leaf directories
/// for an aligned large Object. There are no PTE writes or physical grants.
fn reserve_mapping<
    const A: usize,
    const T: usize,
    const O: usize,
    const R: usize,
    H: crate::gpu::page_tables::Hardware,
>(
    addresses: &mut AddressReservations<A>,
    tables: &mut PageTables<T>,
    memory: &mut crate::memory::ObjectMemory<O, R>,
    hw: &mut H,
    object: crate::memory::Object,
    alignment: u64,
) -> memory::Result<AddressLease> {
    const LARGE: u64 = 2 << 20;
    let mut minimum = 0;
    loop {
        let lease = addresses.reserve_from(object.bytes, alignment, minimum)?;
        if alignment < LARGE || object.bytes < LARGE || object.location.address & (LARGE - 1) != 0 {
            return Ok(lease);
        }
        let conflict = tables.large_slot_conflict(
            memory,
            hw,
            lease.range.address,
            object.bytes & !(LARGE - 1),
        );
        match conflict {
            Ok(None) => return Ok(lease),
            other => {
                // This was an unposted VA candidate only. Return its SAME
                // ticket before searching or propagating the read refusal.
                addresses.release(lease.ticket)?;
                minimum = other?
                    .unwrap()
                    .checked_add(LARGE)
                    .ok_or(memory::Error::NoSpace)?;
            }
        }
    }
}
/// One VA range for `objects` in order, each starting where the one before
/// it ends: a KV built from several extents reads as one contiguous range.
/// Each Object keeps `reserve_mapping`'s large-leaf check at its own offset;
/// a refusal returns every lease it took.
pub(crate) fn reserve_run<
    const A: usize,
    const T: usize,
    const O: usize,
    const R: usize,
    H: crate::gpu::page_tables::Hardware,
>(
    addresses: &mut AddressReservations<A>,
    tables: &mut PageTables<T>,
    memory: &mut crate::memory::ObjectMemory<O, R>,
    hw: &mut H,
    objects: &[crate::memory::Object],
    alignment: u64,
    out: &mut [Option<AddressLease>],
) -> memory::Result<()> {
    const LARGE: u64 = 2 << 20;
    if objects.is_empty() || out.len() < objects.len() {
        return Err(memory::Error::Invalid);
    }
    let total = objects
        .iter()
        .try_fold(0u64, |sum, object| sum.checked_add(object.bytes))
        .ok_or(memory::Error::Invalid)?;
    let mut minimum = 0;
    let base = loop {
        let lease = addresses.reserve_from(total, alignment, minimum)?;
        let mut conflict = Ok(None);
        let mut at = lease.range.address;
        for object in objects {
            if alignment >= LARGE
                && object.bytes >= LARGE
                && object.location.address & (LARGE - 1) == 0
            {
                conflict = tables.large_slot_conflict(memory, hw, at, object.bytes & !(LARGE - 1));
                if !matches!(conflict, Ok(None)) {
                    break;
                }
            }
            at += object.bytes;
        }
        // An unposted VA candidate only: return its SAME ticket either way.
        addresses.release(lease.ticket)?;
        match conflict {
            Ok(None) => break lease.range.address,
            other => {
                minimum = other?
                    .unwrap()
                    .checked_add(LARGE)
                    .ok_or(memory::Error::NoSpace)?
            }
        }
    };
    let mut at = base;
    for (k, object) in objects.iter().enumerate() {
        match addresses.reserve_at(
            Range {
                address: at,
                bytes: object.bytes,
            },
            alignment,
        ) {
            Ok(lease) => out[k] = Some(lease),
            Err(error) => {
                for lease in out[..k].iter_mut().filter_map(Option::take) {
                    let _ = addresses.release(lease.ticket);
                }
                return Err(error);
            }
        }
        at += object.bytes;
    }
    Ok(())
}
// These are the SAME actual physical-object/range budgets as platform Memory,
// never a model, batch, prompt or compiled-kernel count.
struct State<'a> {
    mmu: Option<ActualMmu<'a>>,
    /// The fault ring and access counter buffer this domain's MMU serves.
    events: Option<super::events::Events>,
    tables: Option<PageTables<{ objects::OBJECTS }>>,
    addresses: Option<AddressReservations<{ objects::RANGES }>>,
    domain: Domain,
    owner: Owner,
    channels:
        [Option<crate::gpu::bootstrap::identity::Allocation>; crate::gpu::runlist::Runlists::MAX],
    bindings: [Option<crate::gpu::fault::Binding>; crate::gpu::runlist::Runlists::MAX],
    counter_epoch: crate::memory::access::Epoch,
    failed: Option<memory::Error>,
}
/// Charged retained GPU address-space owner issued only from actual Booted.
/// No automatic destructor unpins tables, frees objects or reclaims a VA.
#[must_use = "Retain the original GPU domain and MMU owner through every mapped user"]
pub struct Space<'a> {
    metadata: MemoryRegion<CoherentRam>,
    state: *mut State<'a>,
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::gpu::simulated::Mmu;
    #[test]
    fn ram_graph_bank_tails_keep_large_leaves_beside_a_live_instance() {
        use crate::image::activation::residency::Part;
        let mut memory = memory::ObjectMemory::<128, 256>::new(97);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 << 20,
                    bytes: 4 << 30,
                },
            )
            .unwrap();
        let arena = memory
            .allocate(Kind::Tensor, Tier::Ram, 2 << 30, 2 << 20)
            .unwrap();
        let managed = Range {
            address: 1 << 30,
            bytes: 4 << 30,
        };
        let mut addresses = AddressReservations::<128>::new(managed).unwrap();
        let mut tables = PageTables::<128>::new_in(
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
            managed,
            Tier::Ram,
        )
        .unwrap();
        let mut hw = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let neighbor = memory
            .allocate(Kind::Program, Tier::Ram, 4096, 4096)
            .unwrap();
        let neighbor_va = addresses.reserve(4096, 4096).unwrap();
        let neighbor_map = tables
            .map(
                &mut memory,
                &mut hw,
                neighbor,
                neighbor_va.range.address,
                &quiet,
            )
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap();
        let charged = memory.stats(Tier::Ram).free_bytes;
        // Actual native bank lengths, including tails smaller than 2 MiB.
        // Each is a view into the original aligned class arena, not a copy.
        for (i, bytes) in [75_726_848, 142_041_088, 350_863_360, 521_474_048]
            .into_iter()
            .enumerate()
        {
            let part = Part {
                object: arena,
                offset: (i as u64 * 512 + 2) << 20,
                bytes,
                va: 0,
            };
            let mut object = memory.get(arena).unwrap();
            object.location.address += part.offset;
            object.bytes = part.bytes;
            let lease = reserve_mapping(
                &mut addresses,
                &mut tables,
                &mut memory,
                &mut hw,
                object,
                part.alignment(),
            )
            .unwrap();
            let mapped = tables
                .map_part(
                    &mut memory,
                    &mut hw,
                    arena,
                    part.offset,
                    part.bytes,
                    lease.range.address,
                    &quiet,
                )
                .unwrap()
                .finish(&mut tables, &mut hw)
                .ok()
                .unwrap();
            assert_eq!(mapped.granule_bytes(), 2 << 20);
            assert_eq!(mapped.bytes(), bytes, "the payload tail is not rounded");
        }
        assert!(memory.objects().count() < 24);
        assert!(charged - memory.stats(Tier::Ram).free_bytes < 24 * 4096);
        assert_eq!(neighbor_map.virtual_address(), neighbor_va.range.address);
        assert_eq!(memory.free(neighbor), Err(memory::Error::Busy));
        assert_eq!(memory.free(arena), Err(memory::Error::Busy));
    }
    #[test]
    fn a_kv_in_pieces_maps_as_one_contiguous_range() {
        use crate::memory::state::transfer::MappedRange;
        let mut memory = memory::ObjectMemory::<64, 64>::new(96);
        for tier in [Tier::Ram, Tier::Vram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: 2 << 20,
                        bytes: 64 << 20,
                    },
                )
                .unwrap();
        }
        // 48 MiB of VRAM free as three 16 MiB holes: a 40 MiB KV in three
        // extents that are not physically adjacent.
        let mut held = [None; 6];
        for (slot, mib) in held.iter_mut().zip([16u64, 2, 16, 2, 16, 12]) {
            *slot = Some(
                memory
                    .allocate(Kind::Tensor, Tier::Vram, mib << 20, 2 << 20)
                    .unwrap(),
            );
        }
        for hole in [0, 2, 4] {
            memory.free(held[hole].unwrap()).unwrap();
        }
        let extents = [16u64, 16, 8].map(|mib| {
            let id = memory
                .allocate(Kind::KvBlock, Tier::Vram, mib << 20, 2 << 20)
                .unwrap();
            memory.get(id).unwrap()
        });
        assert_ne!(
            extents[0].location.address + extents[0].bytes,
            extents[1].location.address
        );
        let managed = Range {
            address: 1 << 30,
            bytes: 1 << 30,
        };
        let mut addresses = AddressReservations::<64>::new(managed).unwrap();
        let mut tables = PageTables::<64>::new_in(
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
            managed,
            Tier::Ram,
        )
        .unwrap();
        let mut hw = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let mut leases = [None; 16];
        reserve_run(
            &mut addresses,
            &mut tables,
            &mut memory,
            &mut hw,
            &extents,
            2 << 20,
            &mut leases,
        )
        .unwrap();
        assert!(leases[3].is_none());
        let base = leases[0].unwrap().range.address;
        let mut at = base;
        let mut maps = std::vec::Vec::new();
        for (extent, lease) in extents.iter().zip(leases) {
            let lease = lease.unwrap();
            assert_eq!(
                (lease.range.address, lease.range.bytes),
                (at, extent.bytes),
                "each extent maps where the one before it ends"
            );
            at += extent.bytes;
            maps.push(
                tables
                    .map(&mut memory, &mut hw, extent.id, lease.range.address, &quiet)
                    .unwrap()
                    .finish(&mut tables, &mut hw)
                    .ok()
                    .unwrap(),
            );
        }
        let more: std::vec::Vec<&Mapping> = maps[1..].iter().collect();
        let kv = MappedRange::over(&maps[0], &more, 0, 40 << 20).unwrap();
        assert_eq!((kv.address(), kv.bytes()), (base, 40 << 20));
        // A run the managed range cannot hold leaves no lease behind.
        let before = addresses.stats();
        let mut big = extents[0];
        big.bytes = 1 << 30;
        let mut refused = [None; 16];
        assert!(reserve_run(
            &mut addresses,
            &mut tables,
            &mut memory,
            &mut hw,
            &[big],
            2 << 20,
            &mut refused,
        )
        .is_err());
        assert!(refused.iter().all(Option::is_none));
        assert_eq!(addresses.stats(), before);
    }
    #[test]
    fn pressure_reuse_keeps_small_tables_and_live_neighbors_without_exhausting_object_metadata() {
        pressure_reuse(128 << 20, 1 << 30);
        pressure_reuse(16 << 30, 32 << 30);
    }
    #[test]
    fn aligned_ram_snapshot_keeps_large_body_small_tail_and_exact_charge() {
        let mut memory = memory::ObjectMemory::<64, 128>::new(97);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 << 20,
                    bytes: 256 << 20,
                },
            )
            .unwrap();
        let bytes = (75 << 21) + 4096;
        let id = memory
            .allocate(Kind::Program, Tier::Ram, bytes, 2 << 20)
            .unwrap();
        let before = memory.stats(Tier::Ram).free_bytes;
        let managed = Range {
            address: 1 << 30,
            bytes: 1 << 30,
        };
        let mut addresses = AddressReservations::<64>::new(managed).unwrap();
        let mut tables = PageTables::<64>::new_in(
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
            managed,
            Tier::Ram,
        )
        .unwrap();
        let mut hw = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let object = memory.get(id).unwrap();
        let lease = reserve_mapping(
            &mut addresses,
            &mut tables,
            &mut memory,
            &mut hw,
            object,
            2 << 20,
        )
        .unwrap();
        let mapping = tables
            .map(&mut memory, &mut hw, id, lease.range.address, &quiet)
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap();
        assert_eq!(mapping.granule_bytes(), 2 << 20);
        assert_eq!(
            mapping.bytes(),
            bytes,
            "no2MiB payload rounding or budget increase"
        );
        assert!(
            memory.objects().count() < 12,
            "RAM payload does not need75 small-page tables"
        );
        assert_eq!(memory.free(id), Err(memory::Error::Busy));
        tables
            .unmap(&mut memory, &mut hw, mapping, &quiet)
            .ok()
            .unwrap()
            .finish(&mut memory, &mut tables, &mut hw)
            .ok()
            .unwrap();
        addresses.release(lease.ticket).unwrap();
        memory.free(id).unwrap();
        assert!(
            memory.stats(Tier::Ram).free_bytes >= before,
            "original payload is returned after its fence"
        );
    }
    fn pressure_reuse(payload: u64, capacity: u64) {
        let mut memory = memory::ObjectMemory::<64, 128>::new(91);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x200000,
                    bytes: 4 << 20,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 0x200000,
                    bytes: capacity,
                },
            )
            .unwrap();
        let managed = Range {
            address: 1 << 30,
            bytes: capacity,
        };
        let mut addresses = AddressReservations::<64>::new(managed).unwrap();
        let mut tables = PageTables::<64>::new_in(
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
            managed,
            Tier::Ram,
        )
        .unwrap();
        let mut hw = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        // A neighboring Ready Instance is still mapped. Pressure may reclaim
        // the second small mapping, but neither replace its retained directory
        // nor reuse the live neighbor's original VA lease.
        let live = memory
            .allocate(Kind::Program, Tier::Vram, 4096, 4096)
            .unwrap();
        let live_va = addresses.reserve(4096, 4096).unwrap();
        let live_map = tables
            .map(&mut memory, &mut hw, live, live_va.range.address, &quiet)
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap();
        let small = memory
            .allocate(Kind::Program, Tier::Vram, 4096, 4096)
            .unwrap();
        let old_va = addresses.reserve(4096, 2 << 20).unwrap();
        let small_map = tables
            .map(&mut memory, &mut hw, small, old_va.range.address, &quiet)
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap();
        tables
            .unmap(&mut memory, &mut hw, small_map, &quiet)
            .ok()
            .unwrap()
            .finish(&mut memory, &mut tables, &mut hw)
            .ok()
            .unwrap();
        memory.free(small).unwrap();
        addresses.release(old_va.ticket).unwrap();
        let big = memory
            .allocate(Kind::Tensor, Tier::Vram, payload, 2 << 20)
            .unwrap();
        let object = memory.get(big).unwrap();
        let naive = addresses.reserve(object.bytes, 2 << 20).unwrap();
        assert_eq!(naive.range.address, old_va.range.address);
        let tables_before = memory
            .objects()
            .filter(|o| o.location.tier == Tier::Ram)
            .count();
        assert_eq!(
            tables
                .map(&mut memory, &mut hw, big, naive.range.address, &quiet)
                .err(),
            Some(memory::Error::Capacity),
            "a retired small directory must not force a cold target into small pages"
        );
        assert_eq!(
            memory
                .objects()
                .filter(|o| o.location.tier == Tier::Ram)
                .count(),
            tables_before,
            "unpublished table admission rolled back every temporary reservation"
        );
        addresses.release(naive.ticket).unwrap();
        let chosen = reserve_mapping(
            &mut addresses,
            &mut tables,
            &mut memory,
            &mut hw,
            object,
            2 << 20,
        )
        .unwrap();
        assert!(chosen.range.address > old_va.range.address);
        assert_eq!(addresses.release(old_va.ticket), Err(memory::Error::Stale));
        let mapping = tables
            .map(&mut memory, &mut hw, big, chosen.range.address, &quiet)
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap();
        assert_eq!(mapping.granule_bytes(), 2 << 20);
        assert!(
            memory
                .objects()
                .filter(|o| o.location.tier == Tier::Ram)
                .count()
                <= tables_before + 2 * (payload >> 30) as usize,
            "large payloads add their normal upper directories, never one small table per2MiB"
        );
        assert_eq!(memory.free(big), Err(memory::Error::Busy));
        assert_eq!(
            tables
                .map(&mut memory, &mut hw, live, live_va.range.address, &quiet)
                .err(),
            Some(memory::Error::Busy),
            "the neighboring Ready mapping has never been overwritten"
        );
        tables
            .unmap(&mut memory, &mut hw, mapping, &quiet)
            .ok()
            .unwrap()
            .finish(&mut memory, &mut tables, &mut hw)
            .ok()
            .unwrap();
        addresses.release(chosen.ticket).unwrap();
        memory.free(big).unwrap();
        tables
            .unmap(&mut memory, &mut hw, live_map, &quiet)
            .ok()
            .unwrap()
            .finish(&mut memory, &mut tables, &mut hw)
            .ok()
            .unwrap();
        addresses.release(live_va.ticket).unwrap();
        memory.free(live).unwrap();
        assert!(addresses.is_empty());
        assert_eq!(memory.stats(Tier::Vram).free_bytes, capacity);
    }
    #[test]
    fn mapping_topology_read_failure_returns_unposted_va_lease() {
        let mut memory = memory::ObjectMemory::<8, 8>::new(92);
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 2 << 20,
                    bytes: 4 << 20,
                },
            )
            .unwrap();
        let id = memory
            .allocate(Kind::KvBlock, Tier::Vram, 2 << 20, 2 << 20)
            .unwrap();
        let object = memory.get(id).unwrap();
        let managed = Range {
            address: 1 << 30,
            bytes: 1 << 30,
        };
        let mut addresses = AddressReservations::<8>::new(managed).unwrap();
        let mut tables = PageTables::<8>::new_in(
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
            managed,
            Tier::Ram,
        )
        .unwrap();
        let mut hw = Mmu {
            refuse_read: true,
            ..Mmu::default()
        };
        assert_eq!(
            reserve_mapping(
                &mut addresses,
                &mut tables,
                &mut memory,
                &mut hw,
                object,
                2 << 20
            )
            .err(),
            Some(memory::Error::Uncertain)
        );
        assert!(addresses.is_empty());
        assert!(hw.words.is_empty());
        let lease = addresses.reserve(object.bytes, 2 << 20).unwrap();
        assert_eq!(lease.range.address, managed.address);
        addresses.release(lease.ticket).unwrap();
        memory.free(id).unwrap();
    }
}
impl<'a> Space<'a> {
    /// Prepare the exact live private domain and original physical grant.
    /// Read inherited mappings before issuing any VA lease, exclude protected
    /// and live intervals in the original address broker, then admit VRAM in
    /// the SAME global Memory table. No model memory is initialized here.
    /// # Safety
    /// Serialized boot/activation owner, before model work starts, with all
    /// original Restore/System resources retained and the actual original
    /// private-VAS/root/VRAM grant still owned. No other VA/PTE allocator or
    /// GPU writer operates on this domain. Failure keeps partial MMU ownership.
    pub unsafe fn new<S: BlockQueue>(
        restore: &mut Restore<'a, S>,
    ) -> core::result::Result<Self, (memory::Error, Option<Self>)> {
        let Some(booted) = restore.booted() else {
            return Err((memory::Error::Busy, None));
        };
        let domain = booted.domain();
        let owner = booted.owner();
        let metadata =
            MemoryRegion::allocate(4, size_of::<State>() as u64, align_of::<State>() as u64)
                .map_err(|e| (e, None))?;
        let state = metadata.pointer().cast::<State>();
        state.write(State {
            mmu: None,
            events: None,
            tables: None,
            addresses: None,
            domain,
            owner,
            channels: core::array::from_fn(|at| booted.channel_allocation(at)),
            bindings: [None; crate::gpu::runlist::Runlists::MAX],
            counter_epoch: crate::memory::access::Epoch::new(),
            failed: None,
        });
        let mut space = Self { metadata, state };
        let result = space.prepare(restore);
        match result {
            Ok(()) => Ok(space),
            Err(e) => {
                (*space.state).failed = Some(e);
                Err((e, Some(space)))
            }
        }
    }
    unsafe fn prepare<S: BlockQueue>(
        &mut self,
        restore: &mut Restore<'a, S>,
    ) -> memory::Result<()> {
        let s = &mut *self.state;
        s.mmu = Some(restore.take_mmu().map_err(|_| memory::Error::Busy)?);
        let root = s.domain.root();
        let root = Location {
            tier: if root.1 == 0 { Tier::Ram } else { Tier::Vram },
            address: root.0,
        };
        // Optional counter/fault attribution facts. Observe the same actual
        // INST/PDB through the original retained MMU; failed observations do
        // not introduce a new boot gate or grant a rooted Binding.
        for (channel, binding) in s.channels.iter().zip(s.bindings.iter_mut()) {
            *binding = channel.and_then(|channel| {
                channel
                    .binding(s.mmu.as_mut().unwrap(), root)
                    .ok()
                    .flatten()
            });
        }
        s.tables = Some(PageTables::new(root, s.domain.extent())?);
        let mut addresses = AddressReservations::new(s.domain.extent())?;
        addresses.exclude(s.domain.protected())?;
        // The actual root is walked through the SAME MMU/PRAMIN port. A
        // metadata expectation never clears PTEs or grants inherited VA reuse.
        s.tables.as_ref().unwrap().inherited_ranges(
            s.mmu.as_mut().unwrap(),
            &[s.domain.protected()],
            |range| addresses.exclude(range),
        )?;
        s.addresses = Some(addresses);
        objects::with_memory(|memory| memory.add_range(Tier::Vram, s.owner.vram()))?;
        Ok(())
    }
    /// Service the GPU's own notification rings for this pass, starting
    /// them on the first call (`events::Events`).
    /// # Safety
    /// The serialized owner pass; nothing else holds this domain's MMU.
    pub unsafe fn service_events(&mut self) -> memory::Result<super::events::Counts> {
        self.service_events_with(|_, _, _, _| {}, |_, _| {})
    }
    /// A sample is delivered only under the original active clear/drain epoch,
    /// observed configuration and an actual rooted channel identity. A fault
    /// goes to `faulted` with the binding of the channel instance it names;
    /// one no binding names is only reported.
    /// # Safety
    /// Same serialized owner as service_events. The callbacks read retained
    /// mappings only and cannot change this Space's mappings/config/epoch.
    pub unsafe fn service_events_with(
        &mut self,
        mut observed: impl FnMut(
            crate::gpu::access::Event,
            crate::gpu::fault::Binding,
            crate::gpu::access::Configuration,
            u64,
        ),
        mut faulted: impl FnMut(crate::gpu::fault::Fault, crate::gpu::fault::Binding),
    ) -> memory::Result<super::events::Counts> {
        self.live()?;
        let s = &mut *self.state;
        let mut port =
            super::events::Port(s.mmu.as_mut().ok_or(memory::Error::Uncertain)?.registers());
        if s.events.is_none() {
            s.events = Some(super::events::Events::start(&mut port)?);
        }
        let epoch = s
            .counter_epoch
            .version()
            .filter(|_| s.counter_epoch.active());
        let bindings = s.bindings;
        Ok(s.events.as_mut().unwrap().service(
            &mut port,
            |event, configuration| {
                let (Some(epoch), Some(configuration)) = (epoch, configuration) else {
                    return;
                };
                if let Some(binding) = bindings.iter().flatten().find(|binding| {
                    binding.instance == event.instance
                        && binding.aperture == event.instance_aperture as u32
                }) {
                    observed(event, *binding, configuration, epoch);
                }
            },
            |fault| {
                if let Some(binding) = bindings.iter().flatten().find(|binding| {
                    binding.instance == fault.instance
                        && binding.aperture == fault.instance_aperture
                }) {
                    faulted(fault, *binding);
                }
            },
        ))
    }
    /// Serve one drained fault in the KV tail its Instance declared
    /// (`demand::Tail::fault`) through this Space's page tables and MMU, in
    /// the one object memory, with the channel binding the fault names and
    /// this domain's root.
    /// # Safety
    /// The serialized owner pass; `tail` is the faulting Instance's own
    /// declaration over its KV `pool`.
    #[cfg(feature = "demand-faults")]
    pub unsafe fn place_fault<const W: usize, const P: usize>(
        &mut self,
        tail: &mut crate::gpu::page_tables::demand::Tail<W>,
        pool: &crate::memory::state::kv::KvPool<P>,
        fault: crate::gpu::fault::Fault,
    ) -> memory::Result<crate::gpu::page_tables::demand::Served> {
        self.live()?;
        let s = &mut *self.state;
        // The Space's own binding, in its metadata for the domain's life,
        // which the pending demand's context keeps until its replay.
        let binding: &'static crate::gpu::fault::Binding = &*(s
            .bindings
            .iter()
            .flatten()
            .find(|binding| {
                binding.instance == fault.instance && binding.aperture == fault.instance_aperture
            })
            .ok_or(memory::Error::Invalid)?
            as *const _);
        let (address, aperture) = s.domain.root();
        let root = Location {
            tier: if aperture == 0 { Tier::Ram } else { Tier::Vram },
            address,
        };
        let context = crate::gpu::page_tables::demand::Context::inherit(binding, root)?;
        objects::with_memory(|memory| {
            tail.fault(
                pool,
                s.tables.as_mut().unwrap(),
                memory,
                s.mmu.as_mut().unwrap(),
                context,
                fault,
            )
        })
    }
    /// Advance the replay of a declared tail's placed extents one step
    /// (`demand::Tail::poll`): how many extents a finished replay served.
    /// # Safety
    /// The serialized owner pass.
    #[cfg(feature = "demand-faults")]
    pub unsafe fn replay_faults<const W: usize>(
        &mut self,
        tail: &mut crate::gpu::page_tables::demand::Tail<W>,
    ) -> memory::Result<usize> {
        self.live()?;
        let s = &mut *self.state;
        tail.poll(s.tables.as_mut().unwrap(), s.mmu.as_mut().unwrap())
    }
    /// Map a declared tail's heads from its KV `pool`'s extents through this
    /// Space's page tables and MMU (`demand::Tail::map_heads`): `Ok(true)`
    /// once every head's Mapping is fenced.
    /// # Safety
    /// The serialized owner pass; the tail's VA is its activation's own KV
    /// reservation in this Space, unused until this returns true.
    #[cfg(feature = "demand-faults")]
    pub unsafe fn map_tail_heads<const W: usize, const P: usize>(
        &mut self,
        tail: &mut crate::gpu::page_tables::demand::Tail<W>,
        pool: &crate::memory::state::kv::KvPool<P>,
    ) -> memory::Result<bool> {
        self.live()?;
        let s = &mut *self.state;
        s.counter_epoch.invalidate();
        objects::with_memory(|memory| {
            tail.map_heads(
                pool,
                s.tables.as_mut().unwrap(),
                memory,
                s.mmu.as_mut().unwrap(),
            )
        })
    }
    /// Unmap everything a declared tail maps and free the extents its
    /// faults placed, in the one object memory (`demand::Tail::release`):
    /// `Ok(true)` once nothing is mapped.
    /// # Safety
    /// The serialized owner pass, once every user of the tail's VA drained.
    #[cfg(feature = "demand-faults")]
    pub unsafe fn release_tail<const W: usize>(
        &mut self,
        tail: &mut crate::gpu::page_tables::demand::Tail<W>,
    ) -> memory::Result<bool> {
        self.live()?;
        let s = &mut *self.state;
        if !tail.is_empty() {
            s.counter_epoch.invalidate();
        }
        objects::with_memory(|memory| {
            tail.release(s.tables.as_mut().unwrap(), memory, s.mmu.as_mut().unwrap())
        })
    }
    pub fn counter_epoch(&self) -> memory::Result<(Option<u64>, bool)> {
        let epoch = &self.live()?.counter_epoch;
        Ok((epoch.version(), epoch.active()))
    }
    /// One tick of the original counter notification producer's DMA drainage.
    pub(crate) unsafe fn pause_counter_notifications(&mut self) -> memory::Result<bool> {
        self.live()?;
        let state = &mut *self.state;
        let mut port = super::events::Port(state.mmu.as_mut().unwrap().registers());
        if state.events.is_none() {
            state.events = Some(super::events::Events::start(&mut port)?);
        }
        state.events.as_mut().unwrap().pause(&mut port)
    }
    /// # Safety
    /// The exact original clear Step completed after pause returned true.
    pub(crate) unsafe fn arm_counter_notifications(
        &mut self,
        version: u64,
    ) -> memory::Result<bool> {
        self.live()?;
        let state = &mut *self.state;
        if state.counter_epoch.version() != Some(version) {
            return Ok(false);
        }
        let mut port = super::events::Port(state.mmu.as_mut().unwrap().registers());
        state
            .events
            .as_mut()
            .ok_or(memory::Error::Invalid)?
            .restart(&mut port)?;
        Ok(state.counter_epoch.arm(version))
    }
    fn live(&self) -> memory::Result<&State<'a>> {
        let s = unsafe { &*self.state };
        if let Some(e) = s.failed {
            return Err(e);
        }
        if s.tables.as_ref().is_none_or(|t| t.uncertain())
            || s.mmu.as_ref().is_none_or(|m| m.uncertain())
            || s.addresses.is_none()
        {
            return Err(memory::Error::Uncertain);
        }
        Ok(s)
    }
    /// The actual acknowledged private root/identity, not a model-ready flag.
    /// The managed user-VA interval this Space's page tables serve, which is
    /// the domain's own extent. A reservation outside it can be granted by
    /// the address broker and still be unmappable, so a caller that maps a
    /// fresh object wants to see both numbers.
    pub fn managed(&self) -> memory::Result<Range> {
        Ok(self.live()?.domain.extent())
    }
    /// The retained metadata Object that scopes this Space's reservations.
    pub fn metadata_object(&self) -> ObjectId {
        self.metadata.object()
    }

    pub fn domain(&self) -> memory::Result<Domain> {
        Ok(self.live()?.domain)
    }
    /// Rooted identity observed through this Space's acknowledged native
    /// allocation and actual INST PDB. It grants no sampling/clear epoch.
    pub fn channel_binding(
        &self,
        channel: u32,
    ) -> memory::Result<Option<crate::gpu::fault::Binding>> {
        Ok(self
            .live()?
            .bindings
            .iter()
            .flatten()
            .find(|binding| binding.channel == channel as u64)
            .copied())
    }
    pub fn channel_allocation(
        &self,
        channel: u32,
    ) -> memory::Result<Option<crate::gpu::bootstrap::identity::Allocation>> {
        Ok(self
            .live()?
            .channels
            .iter()
            .flatten()
            .find(|allocation| allocation.channel() == channel)
            .copied())
    }
    /// Read this acknowledged channel's original INST/PDB through the same
    /// retained MMU port. Copy transfers need matching root/aperture, without
    /// making the replayable-fault claim `channel_binding` additionally needs.
    pub fn channel_shares_root(&mut self, channel: u32) -> memory::Result<bool> {
        let allocation = self.channel_allocation(channel)?;
        let Some(allocation) = allocation else {
            return Ok(false);
        };
        let state = unsafe { &mut *self.state };
        let (address, aperture) = state.domain.root();
        allocation.shares_root(
            state.mmu.as_mut().ok_or(memory::Error::Uncertain)?,
            Location {
                address,
                tier: if aperture == 0 { Tier::Ram } else { Tier::Vram },
            },
        )
    }
    /// Reserve in the original VA broker; no physical memory or PTE changes.
    pub fn reserve(&mut self, bytes: u64, alignment: u64) -> memory::Result<Reservation> {
        self.live()?;
        let lease = unsafe {
            (*self.state)
                .addresses
                .as_mut()
                .unwrap()
                .reserve(bytes, alignment)
        }?;
        Ok(Reservation {
            lease,
            owner: self.metadata.object(),
        })
    }
    /// Reserve for this actual Object, using its physical alignment and the
    /// existing PTE topology. Logical driver windows still use `reserve`.
    /// No mapping/fence is granted and no retained directory is overwritten.
    pub fn reserve_object(&mut self, id: ObjectId, alignment: u64) -> memory::Result<Reservation> {
        self.reserve_object_view(id, alignment, None)
    }
    /// Reserve an actual subrange, with the same physical/PTE topology logic.
    pub fn reserve_part(
        &mut self,
        id: ObjectId,
        offset: u64,
        bytes: u64,
        alignment: u64,
    ) -> memory::Result<Reservation> {
        self.reserve_object_view(id, alignment, Some((offset, bytes)))
    }
    /// Reserve one VA range for these Objects in order, each where the one
    /// before it ends (`reserve_run`), as one Reservation each: a KV built
    /// from several extents maps as one contiguous range.
    pub fn reserve_run(
        &mut self,
        ids: &[ObjectId],
        alignment: u64,
        out: &mut [Option<Reservation>],
    ) -> memory::Result<()> {
        use crate::memory::state::kv::KV_EXTENTS;
        self.live()?;
        if ids.is_empty() || ids.len() > KV_EXTENTS || out.len() < ids.len() {
            return Err(memory::Error::Invalid);
        }
        let s = unsafe { &mut *self.state };
        let mut leases = [None; KV_EXTENTS];
        unsafe {
            objects::with_memory(|memory| {
                let mut found = [memory.get(ids[0])?; KV_EXTENTS];
                for (slot, &id) in found.iter_mut().zip(ids) {
                    *slot = memory.get(id)?;
                }
                reserve_run(
                    s.addresses.as_mut().unwrap(),
                    s.tables.as_mut().unwrap(),
                    memory,
                    s.mmu.as_mut().unwrap(),
                    &found[..ids.len()],
                    alignment,
                    &mut leases,
                )
            })
        }?;
        let owner = self.metadata.object();
        for (slot, lease) in out.iter_mut().zip(leases).take(ids.len()) {
            *slot = lease.map(|lease| Reservation { lease, owner });
        }
        Ok(())
    }
    fn reserve_object_view(
        &mut self,
        id: ObjectId,
        alignment: u64,
        view: Option<(u64, u64)>,
    ) -> memory::Result<Reservation> {
        self.live()?;
        let s = unsafe { &mut *self.state };
        let lease = unsafe {
            objects::with_memory(|memory| {
                let mut object = memory.get(id)?;
                if let Some((offset, bytes)) = view {
                    if bytes == 0 || offset > object.bytes || bytes > object.bytes - offset {
                        return Err(memory::Error::Invalid);
                    }
                    object.location.address = object
                        .location
                        .address
                        .checked_add(offset)
                        .ok_or(memory::Error::Invalid)?;
                    object.bytes = bytes;
                }
                reserve_mapping(
                    s.addresses.as_mut().unwrap(),
                    s.tables.as_mut().unwrap(),
                    memory,
                    s.mmu.as_mut().unwrap(),
                    object,
                    alignment,
                )
            })
        }?;
        Ok(Reservation {
            lease,
            owner: self.metadata.object(),
        })
    }
    /// Reserve the exact VA range the Image names, in the same broker.
    ///
    /// A graph Image's alias table is the layout its own modules were built
    /// for, so a bank's mapping must land on that address, not on whichever
    /// range the broker would hand out. The broker refuses an overlapping or
    /// unaligned request, which is the same admission a fresh reserve gets.
    pub fn reserve_at(
        &mut self,
        range: memory::Range,
        alignment: u64,
    ) -> memory::Result<Reservation> {
        self.live()?;
        if range.address & (alignment - 1) != 0 {
            return Err(memory::Error::Invalid);
        }
        let lease = unsafe {
            (*self.state)
                .addresses
                .as_mut()
                .unwrap()
                .reserve_at(range, alignment)
        }?;
        Ok(Reservation {
            lease,
            owner: self.metadata.object(),
        })
    }
    /// Allocate physical backing in the SAME Memory table, with page-rounded
    /// size. No data, mapping, upload or model readiness follows allocation.
    pub fn allocate(
        &mut self,
        kind: Kind,
        tier: Tier,
        bytes: u64,
        alignment: u64,
    ) -> memory::Result<ObjectId> {
        self.live()?;
        if tier == Tier::Disk || bytes == 0 || !alignment.is_power_of_two() || alignment < 4096 {
            return Err(memory::Error::Invalid);
        }
        let bytes = bytes.checked_add(4095).ok_or(memory::Error::Invalid)? & !4095;
        unsafe {
            objects::with_memory(|m| {
                let result = m.allocate(kind, tier, bytes, alignment);
                #[cfg(all(feature = "kernel", target_os = "none"))]
                if let Err(error) = result {
                    use crate::log::{role_hex, write_str};
                    let stats = m.stats(tier);
                    write_str(c"ROLE_OBJECT_ALLOCATION_REFUSED".as_ptr().cast());
                    for (label, value) in [
                        (c" tier=", tier as u64),
                        (c" kind=", kind as u64),
                        (c" bytes=", bytes),
                        (c" alignment=", alignment),
                        (c" total=", stats.total_bytes),
                        (c" free=", stats.free_bytes),
                        (
                            c" largest_aligned=",
                            m.largest_free_aligned(tier, alignment).unwrap_or(0),
                        ),
                        (c" live_objects=", m.objects().count() as u64),
                        (c" object_capacity=", objects::OBJECTS as u64),
                        (c" code=", error as u64),
                    ] {
                        write_str(label.as_ptr().cast());
                        role_hex(value);
                    }
                    write_str(c"; original_owners_retained\n".as_ptr().cast());
                }
                result
            })
        }
    }
    /// Post original PTE writes/invalidation for this fresh reservation. The
    /// pending value retains the same physical Object pin and VA ownership.
    /// # Safety
    /// No accepted work may use this affected VA until its MMU fence. A fresh
    /// exclusive reservation has no users and excludes inherited/live ranges.
    /// Reused affected ranges require their prior real work fence; another
    /// Image's old bootstrap fence is not a proof for them. Unrelated mappings
    /// remain retained and unchanged. Allocation/nonempty pointers alone are
    /// never a proof that an already used range has drained.
    pub unsafe fn map(
        &mut self,
        id: ObjectId,
        reservation: Reservation,
    ) -> core::result::Result<Pending, (memory::Error, Reservation)> {
        if let Err(e) = self.live() {
            return Err((e, reservation));
        }
        if reservation.owner != self.metadata.object() {
            return Err((memory::Error::Stale, reservation));
        }
        let object = match objects::with_memory(|m| m.get(id)) {
            Ok(o) => o,
            Err(e) => return Err((e, reservation)),
        };
        if object.bytes != reservation.lease.range.bytes {
            return Err((memory::Error::Invalid, reservation));
        }
        let s = &mut *self.state;
        if matches!(object.kind, Kind::KvBlock | Kind::Tensor) {
            s.counter_epoch.invalidate();
        }
        let quiet = Quiescent::after_work_fence();
        match objects::with_memory(|m| {
            s.tables.as_mut().unwrap().map(
                m,
                s.mmu.as_mut().unwrap(),
                id,
                reservation.lease.range.address,
                &quiet,
            )
        }) {
            Ok(mapping) => Ok(Pending {
                mapping,
                reservation,
            }),
            Err(e) => Err((e, reservation)),
        }
    }
    /// Map part of an Object: the reservation's bytes, starting `offset`
    /// bytes into the Object (`PageTables::map_part`).
    /// # Safety
    /// As for `map`.
    pub unsafe fn map_part(
        &mut self,
        id: ObjectId,
        offset: u64,
        reservation: Reservation,
    ) -> core::result::Result<Pending, (memory::Error, Reservation)> {
        if let Err(e) = self.live() {
            return Err((e, reservation));
        }
        if reservation.owner != self.metadata.object() {
            return Err((memory::Error::Stale, reservation));
        }
        let object = match objects::with_memory(|m| m.get(id)) {
            Ok(o) => o,
            Err(e) => return Err((e, reservation)),
        };
        if offset > object.bytes || reservation.lease.range.bytes > object.bytes - offset {
            return Err((memory::Error::Invalid, reservation));
        }
        let s = &mut *self.state;
        if matches!(object.kind, Kind::KvBlock | Kind::Tensor) {
            s.counter_epoch.invalidate();
        }
        let quiet = Quiescent::after_work_fence();
        match objects::with_memory(|m| {
            s.tables.as_mut().unwrap().map_part(
                m,
                s.mmu.as_mut().unwrap(),
                id,
                offset,
                reservation.lease.range.bytes,
                reservation.lease.range.address,
                &quiet,
            )
        }) {
            Ok(mapping) => Ok(Pending {
                mapping,
                reservation,
            }),
            Err(e) => Err((e, reservation)),
        }
    }
}
/// One original VA ticket, bound to its original charged Space generation.
/// Its private fields cannot be forged by an unrelated safe caller.
#[must_use = "Retain original VA ownership through mapping/recovery"]
pub struct Reservation {
    lease: AddressLease,
    owner: ObjectId,
}
impl Reservation {
    /// Reserved actual VA interval, not physical RAM or a Mapping grant.
    pub fn range(&self) -> Range {
        self.lease.range
    }
}
/// Original pending MMU fence and its original VA owner.
#[must_use = "A pending MMU update grants no device-visible Mapping"]
pub struct Pending {
    mapping: PendingMap<u64>,
    reservation: Reservation,
}
impl Pending {
    /// Finish only this exact Space/root's original MMU ticket. Busy/unknown
    /// returns the same pending resources and never releases their pins.
    pub fn finish(
        self,
        space: &mut Space<'_>,
    ) -> core::result::Result<Mapped, (memory::Error, Self)> {
        if let Err(e) = space.live() {
            return Err((e, self));
        }
        if self.reservation.owner != space.metadata.object() {
            return Err((memory::Error::Stale, self));
        }
        let s = unsafe { &mut *space.state };
        match self
            .mapping
            .finish(s.tables.as_mut().unwrap(), s.mmu.as_mut().unwrap())
        {
            Ok(mapping) => Ok(Mapped {
                mapping,
                reservation: self.reservation,
            }),
            Err((e, mapping)) => Err((
                e,
                Self {
                    mapping,
                    reservation: self.reservation,
                },
            )),
        }
    }
}
/// A fenced original Mapping and original VA ticket, without initialized data.
#[must_use = "Keep Mapping and VA owners through all device readers or reset"]
pub struct Mapped {
    mapping: Mapping,
    reservation: Reservation,
}
impl Mapped {
    #[cfg(test)]
    pub(crate) fn fenced_fixture(mapping: Mapping, lease: AddressLease) -> Self {
        let owner = mapping.object();
        Self {
            mapping,
            reservation: Reservation { lease, owner },
        }
    }
    /// The SAME original PTE Mapping used by model bindings/CE/Programs.
    pub fn mapping(&self) -> &Mapping {
        &self.mapping
    }
    /// Original reserved range, including only its real retained backing.
    pub fn range(&self) -> Range {
        self.reservation.lease.range
    }
}

impl Mapped {
    /// Hand the original mapping and VA reservation to its retirement owner.
    /// The caller places `Unmap::op()` in its own Step and returns this VA
    /// reservation only after that exact device fence completes.
    /// # Safety
    /// Every compiler, CPU view and accepted user has drained and will not
    /// run again. Keep physical backing through retirement or recovery.
    pub unsafe fn into_unmap(self) -> (crate::gpu::retirement::Unmap<u64>, Reservation) {
        (
            crate::gpu::retirement::Unmap::after_work_fence(self.mapping),
            self.reservation,
        )
    }
}
impl Space<'_> {
    /// Return an unmapped original VA capability to the same address owner.
    pub fn release(
        &mut self,
        reservation: Reservation,
    ) -> core::result::Result<(), (memory::Error, Reservation)> {
        let result = (|| {
            self.live()?;
            if reservation.owner != self.metadata.object() {
                return Err(memory::Error::Stale);
            }
            unsafe {
                (*self.state)
                    .addresses
                    .as_mut()
                    .unwrap()
                    .release(reservation.lease.ticket)
            }
        })();
        result.map_err(|e| (e, reservation))
    }
    /// Borrow the original unmap Device for one serialized owner pass.
    /// The caller owns scheduling and exact completion routing in its Step;
    /// this mechanism neither builds a graph nor publishes VA retirement.
    pub fn with_unmap_device<T>(
        &mut self,
        unmap: &mut crate::gpu::retirement::Unmap<u64>,
        action: impl FnOnce(&mut dyn crate::resources::Device) -> crate::Result<T>,
    ) -> crate::Result<T> {
        self.live().map_err(|_| crate::Error::Quarantined)?;
        let state = unsafe { &mut *self.state };
        unsafe {
            objects::with_memory(|memory| {
                if !unmap.finished() {
                    if let crate::resources::Op::Unmap { object, .. } = unmap.op() {
                        if memory
                            .get(object)
                            .is_ok_and(|object| matches!(object.kind, Kind::KvBlock | Kind::Tensor))
                        {
                            state.counter_epoch.invalidate();
                        }
                    }
                }
                let mut device = unmap.device(
                    memory,
                    state.tables.as_mut().unwrap(),
                    state.mmu.as_mut().unwrap(),
                );
                action(&mut device)
            })
        }
    }
    /// Free only the original unpinned backing after its users/MMU fenced.
    pub fn free(&mut self, id: ObjectId) -> memory::Result<()> {
        self.live()?;
        unsafe { objects::with_memory(|m| m.free(id)) }
    }
}
