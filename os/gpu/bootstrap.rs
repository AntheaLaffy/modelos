// SPDX-License-Identifier: MIT
//! Consume the existing producer's NativeContext v2 (288-byte) ABI. Parsing
//! is metadata only; actual bootstrap execution/idle/MMU fences remain an
//! explicit unsafe provider boundary. `execution` advances the original boot
//! operations through the existing Engine Step; it has no owner loop.
use super::{
    channel::{Aliases, Channel, Pending},
    Error, Result,
};
use crate::{
    memory::{Lease, ObjectMemory, Tier},
    resources::{ObjectId, Range},
};
use core::{cell::UnsafeCell, mem::size_of, ptr};
const PAGE: u64 = 4096;
/// Original wire geometry, not a model or Request capacity.
pub const CONTEXT_BYTES: usize = 36 * 8;
/// The actual inherited engine role, independent of ordinal/model.
pub use super::channel::Engine as Role;
/// Checked immutable producer metadata. Copying it retains no RAM/BAR owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context {
    words: [u64; 36],
}
fn contains(range: Range, at: u64, bytes: u64) -> bool {
    bytes != 0
        && at >= range.address
        && at.checked_add(bytes).is_some_and(|end| {
            range
                .address
                .checked_add(range.bytes)
                .is_some_and(|stop| end <= stop)
        })
}
impl Context {
    /// Decode exactly the SAME original little-endian record42/boot op30.
    /// Success does not grant allocation, mapping, channel-idle or Ready proof.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != CONTEXT_BYTES {
            return Err(Error::Invalid);
        }
        let mut words = [0; 36];
        for (w, b) in words.iter_mut().zip(bytes.chunks_exact(8)) {
            *w = u64::from_le_bytes(b.try_into().unwrap());
        }
        let c = Self { words };
        let w = &c.words;
        if w[0] != 2
            || w[1..6].iter().any(|n| *n == 0 || *n > u32::MAX as u64)
            || !matches!(w[6], 0 | 0xcec0)
            || w[7] == 0
            || w[7] >= u32::MAX as u64
            || w[8] == 0
            || w[8] & 4095 != 0
            || w[9] != 65536
            || w[8].checked_add(w[9] + 4096).is_none_or(|n| n > 1 << 40)
            || w[26] != 0
            || w[27] != 1024
            || w[28] != 8192
            || w[29] != w[8] + w[9]
            || w[30] != 4096
            || w[31] == 0
            || w[31] & 4095 != 0
            || w[31].checked_add(PAGE).is_none()
            || w[32] == 0
            || w[32] & 4095 != 0
            || w[33] != 65536
            || w[32].checked_add(w[33]).is_none()
            || w[34] != 0xcab5
            || w[35] == 0
            || w[35] > u32::MAX as u64
            || w[35] == w[5]
        {
            return Err(Error::Invalid);
        }
        for i in 0..16 {
            let page = w[10 + i];
            if page == 0
                || page & 4095 != 0
                || page.checked_add(PAGE).is_none()
                || page == w[31]
                || w[10..10 + i].contains(&page)
            {
                return Err(Error::Invalid);
            }
        }
        if w[10].checked_add(PAGE) != Some(w[11]) {
            return Err(Error::Invalid);
        }
        Ok(c)
    }
    /// Actual RM resource identity, NOT an OS runlist channel index.
    pub fn channel(&self) -> u32 {
        self.words[5] as u32
    }
    /// Actual engine class from the producer, never inferred by position.
    pub fn role(&self) -> Role {
        if self.words[6] == 0 {
            Role::Copy
        } else {
            Role::Compute
        }
    }
    /// Actual hardware FIFO capacity from this same validated context record.
    /// This sizes CPU transport metadata, never model/request storage.
    pub fn fifo_entries(&self) -> usize {
        self.words[27] as usize
    }
    /// Actual original doorbell resource range; not a CPU pointer or peer bus.
    pub fn doorbell(&self) -> Range {
        Range {
            address: self.words[32],
            bytes: self.words[33],
        }
    }
    /// GPU virtual queue arena, whose physical pages stay separately owned.
    pub fn arena(&self) -> Range {
        Range {
            address: self.words[8],
            bytes: self.words[9],
        }
    }
    /// An actual producer-owned RAM page, not a free-space allocation hint.
    pub fn page(&self, index: usize) -> Result<u64> {
        if index >= 16 {
            return Err(Error::Bounds);
        }
        Ok(self.words[10 + index])
    }
    /// Actual notifier page that must remain owned even without model work.
    pub fn error_page(&self) -> u64 {
        self.words[31]
    }
    /// Handoff onto the EXISTING Channel transport; retain its physical pins,
    /// CPU views, doorbell and charged pending metadata in the returned lifetime.
    /// # Safety
    /// Full GPU bootstrap and prior GPU/firmware work ACTUALLY fenced. These
    /// are the same producer's exact exclusive RAM/BAR mappings in this GPU
    /// context, with real CPU coherence/MMU visibility; no other submitter or
    /// resource writer exists until final Channel/Device drainage or reset.
    /// A zero USERD cursor or parsed record cannot prove this precondition.
    /// FIFO's first two pages have one real contiguous CPU alias, not merely
    /// adjacent integers. None of the returned lifetime's resources may move.
    pub unsafe fn inherit<'a>(
        &self,
        ram: &[Ram<'a>],
        doorbell: Doorbell<'a>,
        pending: PendingStorage<'a>,
    ) -> core::result::Result<Channel<'a>, (Error, Doorbell<'a>, PendingStorage<'a>)> {
        let valid = (|| {
            if pending.cpu.len() != self.words[27] as usize - 1
                || !contains(doorbell.physical, self.words[32], self.words[33])
            {
                return Err(Error::Invalid);
            }
            for p in self.words[10..26].iter().copied().chain([self.words[31]]) {
                if ram.iter().filter(|r| contains(r.physical, p, PAGE)).count() != 1 {
                    return Err(Error::Missing);
                }
            }
            let cpu = |pa: u64, n: u64| -> Result<*mut u8> {
                let r = ram
                    .iter()
                    .find(|r| contains(r.physical, pa, n))
                    .ok_or(Error::Missing)?;
                Ok(r.cpu
                    .as_ptr()
                    .cast::<u8>()
                    .cast_mut()
                    .add((pa - r.physical.address) as usize))
            };
            let fifo = cpu(self.words[10], 8192)?.cast::<u64>();
            let userd = cpu(self.words[12], PAGE)?.cast::<u32>();
            let bell = doorbell
                .cpu
                .as_ptr()
                .cast::<u32>()
                .cast_mut()
                .add(((self.words[32] - doorbell.physical.address) / 4) as usize);
            let pending_range = Range {
                address: pending.cpu.as_ptr() as u64,
                bytes: core::mem::size_of_val(pending.cpu) as u64,
            };
            let overlap = |a: Range, b: Range| {
                a.address < b.address + b.bytes && b.address < a.address + a.bytes
            };
            for r in ram {
                if (pending.physical.address < r.physical.address + r.physical.bytes
                    && r.physical.address < pending.physical.address + pending.physical.bytes)
                    || overlap(
                        pending_range,
                        Range {
                            address: r.cpu.as_ptr() as u64,
                            bytes: r.cpu.len() as u64,
                        },
                    )
                {
                    return Err(Error::Invalid);
                }
            }
            if overlap(
                pending_range,
                Range {
                    address: doorbell.cpu.as_ptr() as u64,
                    bytes: core::mem::size_of_val(doorbell.cpu) as u64,
                },
            ) {
                return Err(Error::Invalid);
            }
            if ptr::read_volatile(userd.add(0x8c / 4)) != 0 {
                return Err(Error::Busy);
            }
            Ok(Aliases {
                fifo,
                entries: self.words[27] as u32,
                userd,
                userd_bytes: PAGE as usize,
                doorbell: bell,
                doorbell_bytes: self.words[33] as usize,
                token: self.words[7] as u32,
            })
        })();
        let aliases = match valid {
            Ok(a) => a,
            Err(e) => return Err((e, doorbell, pending)),
        };
        match Channel::inherit_engine(
            aliases,
            crate::resources::table::Table::from_raw_parts(
                pending.cpu.as_mut_ptr(),
                pending.cpu.len(),
            ),
            self.role(),
        ) {
            Ok(c) => Ok(c),
            Err(e) => Err((e, doorbell, pending)),
        }
    }
}
/// One original Memory pin and its exact coherent CPU RAM alias. The immutable
/// borrow prevents returning that pin while an inherited Channel still lives.
pub struct Ram<'a> {
    _lease: &'a Lease,
    physical: Range,
    cpu: &'a [UnsafeCell<u8>],
    object: ObjectId,
}
impl<'a> Ram<'a> {
    /// # Safety
    /// memory is the SAME table that issued lease. cpu is its EXACT coherent
    /// CPU alias after actual mapping/init fences, retained/exclusive through
    /// every accepted reader or reset. Object offsets are physical RAM here.
    pub unsafe fn after_mapping<const O: usize, const R: usize>(
        memory: &ObjectMemory<O, R>,
        lease: &'a Lease,
        cpu: &'a [UnsafeCell<u8>],
    ) -> Result<Self> {
        let object = memory.get(lease.object()).map_err(|_| Error::Invalid)?;
        if object.location.tier != Tier::Ram
            || object.bytes != cpu.len() as u64
            || cpu.is_empty()
            || cpu.as_ptr() as usize & 7 != 0
            || object.location.address.checked_add(object.bytes).is_none()
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            _lease: lease,
            physical: Range {
                address: object.location.address,
                bytes: object.bytes,
            },
            cpu,
            object: object.id,
        })
    }
    pub(crate) fn physical(&self) -> Range {
        self.physical
    }
    pub(crate) fn read_bytes(&self, offset: usize, out: &mut [u8]) -> Result<()> {
        let source = self
            .cpu
            .get(offset..offset.checked_add(out.len()).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        for (dst, src) in out.iter_mut().zip(source) {
            *dst = unsafe { ptr::read_volatile(src.get()) };
        }
        Ok(())
    }
    pub(crate) fn write_bytes(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        let target = self
            .cpu
            .get(offset..offset.checked_add(bytes.len()).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        for (dst, src) in target.iter().zip(bytes) {
            unsafe {
                ptr::write_volatile(dst.get(), *src);
            }
        }
        Ok(())
    }
    // Reborrow the SAME original pin for the sole serialized GSP transport.
    // This cannot outlive the retained RAM owner or introduce another writer.
    pub(super) fn reborrow(&self) -> Ram<'_> {
        Ram {
            _lease: self._lease,
            physical: self.physical,
            cpu: self.cpu,
            object: self.object,
        }
    }
    pub(super) fn cpu_range(&self) -> (usize, usize) {
        (self.cpu.as_ptr() as usize, self.cpu.len())
    }
    pub(crate) fn flush_bytes(&self, offset: usize, bytes: usize) -> Result<()> {
        let end = offset
            .checked_add(bytes)
            .filter(|end| *end <= self.cpu.len())
            .ok_or(Error::Bounds)?;
        #[cfg(target_arch = "x86_64")]
        {
            let start = self.cpu.as_ptr() as usize + offset;
            let stop = self.cpu.as_ptr() as usize + end;
            for at in (start & !63..stop).step_by(64) {
                unsafe {
                    core::arch::x86_64::_mm_clflush(at as *const u8);
                }
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = end;
            Err(Error::Unsupported)
        }
    }
    /// The exact same parent Object generation, not an address-derived ID.
    pub fn object(&self) -> ObjectId {
        self.object
    }
}
/// Exact caller-charged pending table and its original Memory pin. This is
/// CPU-only queue metadata, not a second allocator or transport.
pub struct PendingStorage<'a> {
    _lease: &'a Lease,
    physical: Range,
    cpu: &'a mut [Pending],
}
impl<'a> PendingStorage<'a> {
    /// Caller-owned CPU bookkeeping before admission or after a refusal. The
    /// Channel owns the exclusive slice once handoff succeeds.
    pub fn entries(&self) -> &[Pending] {
        self.cpu
    }

    /// # Safety
    /// Same table and exact exclusive CPU alias/visibility/retention contract
    /// as Ram::after_mapping, with no previous live Pending records or users.
    pub unsafe fn after_mapping<const O: usize, const R: usize>(
        memory: &ObjectMemory<O, R>,
        lease: &'a Lease,
        cpu: &'a mut [Pending],
    ) -> Result<Self> {
        let object = memory.get(lease.object()).map_err(|_| Error::Invalid)?;
        let bytes = core::mem::size_of_val(cpu) as u64;
        if cpu.is_empty()
            || object.location.tier != Tier::Ram
            || bytes > object.bytes
            || object.location.address.checked_add(object.bytes).is_none()
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            _lease: lease,
            physical: Range {
                address: object.location.address,
                bytes,
            },
            cpu,
        })
    }
}
/// Actual PCI doorbell resource and retained strong-uncached CPU mapping.
/// It is neither an allocator nor a declaration that bootstrap completed.
pub struct Doorbell<'a> {
    physical: Range,
    cpu: &'a [UnsafeCell<u32>],
}
impl<'a> Doorbell<'a> {
    /// # Safety
    /// This is the actual retained device BAR mapping and resource PA, with
    /// correct MMIO attributes and exclusive ownership through drain/reset.
    pub unsafe fn after_mapping(physical: u64, cpu: &'a mut [u32]) -> Result<Self> {
        let cells = core::slice::from_raw_parts(cpu.as_ptr().cast::<UnsafeCell<u32>>(), cpu.len());
        Self::after_cells(physical, cells)
    }
    /// Same retained strongly-uncached MMIO cells. The single device owner
    /// serializes all tokenized channel posts; overlapping BAR references are
    /// shared UnsafeCell views, never overlapping mutable Rust slices.
    /// # Safety
    /// Same actual mapping/retention and serialized-writer contract as above.
    pub(crate) unsafe fn after_cells(physical: u64, cpu: &'a [UnsafeCell<u32>]) -> Result<Self> {
        let bytes = cpu
            .len()
            .checked_mul(size_of::<u32>())
            .ok_or(Error::Bounds)?;
        if physical == 0
            || physical & 4095 != 0
            || bytes == 0
            || physical.checked_add(bytes as u64).is_none()
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            physical: Range {
                address: physical,
                bytes: bytes as u64,
            },
            cpu,
        })
    }
}
/// Borrowed existing 24-byte operation framing. This reads only native context
/// metadata; it does NOT execute/skip other operations or publish GPU Ready.
pub struct Contexts<'a> {
    tape: &'a [u8],
    count: usize,
}
fn record(bytes: &[u8], offset: usize) -> Result<(u32, u64, u64, &[u8], usize)> {
    let head = bytes
        .get(offset..offset.checked_add(24).ok_or(Error::Bounds)?)
        .ok_or(Error::Bounds)?;
    let kind = u32::from_le_bytes(head[0..4].try_into().unwrap());
    let n = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
    let address = u64::from_le_bytes(head[8..16].try_into().unwrap());
    let value = u64::from_le_bytes(head[16..24].try_into().unwrap());
    let next = offset
        .checked_add(24)
        .and_then(|n0| n0.checked_add(n))
        .ok_or(Error::Bounds)?;
    Ok((
        kind,
        address,
        value,
        bytes.get(offset + 24..next).ok_or(Error::Bounds)?,
        next,
    ))
}
impl<'a> Contexts<'a> {
    /// Validate every record boundary and all native context identities/pages.
    /// Counts follow the tape; no fixed channel/model/Request array is created.
    pub fn parse(tape: &'a [u8]) -> Result<Self> {
        let mut view = Self { tape, count: 0 };
        let mut offset = 0;
        while offset < tape.len() {
            let (kind, address, value, payload, next) = record(tape, offset)?;
            if kind == 30 {
                if address != 0 || value != 0 {
                    return Err(Error::Invalid);
                }
                let context = Context::parse(payload)?;
                if view.count == 0 && context.role() != Role::Compute {
                    return Err(Error::Invalid);
                }
                for i in 0..view.count {
                    let old = view.get(i)?;
                    if context.words[1..5] != old.words[1..5]
                        || context.doorbell() != old.doorbell()
                        || context.channel() == old.channel()
                        || context.words[7] == old.words[7]
                    {
                        return Err(Error::Invalid);
                    }
                    for p in context.words[10..26]
                        .iter()
                        .copied()
                        .chain([context.error_page()])
                    {
                        if old.words[10..26].contains(&p) || old.error_page() == p {
                            return Err(Error::Invalid);
                        }
                    }
                }
                view.count = view.count.checked_add(1).ok_or(Error::Bounds)?;
            }
            offset = next;
        }
        Ok(view)
    }
    /// Number of actual native handoffs, independent of model count.
    pub fn len(&self) -> usize {
        self.count
    }
    /// No native channel record was present; this is never a Ready fallback.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// Borrow-free decoded value; no hardware or Memory owner is acquired.
    pub fn get(&self, index: usize) -> Result<Context> {
        if index >= self.count {
            return Err(Error::Bounds);
        }
        let (mut offset, mut seen) = (0, 0);
        while offset < self.tape.len() {
            let (kind, _, _, payload, next) = record(self.tape, offset)?;
            if kind == 30 {
                if seen == index {
                    return Context::parse(payload);
                }
                seen += 1;
            }
            offset = next;
        }
        Err(Error::Bounds)
    }
}

/// Actual-request/live-reply private VAS evidence.
pub mod domain;
/// Bounded original bootstrap execution on the existing Engine Step.
pub mod execution;

/// Retained actual RAM/BAR ports and the same live GSP ring.
pub mod ports;

/// Original hardware facts and actual PCI resource admission.
pub mod hardware;

/// Live acknowledged native channel INST descriptors.
pub mod identity;
mod posting;
mod preemption;
pub mod schedule;
/// Live acknowledged GPU compute geometry for original Program recipes.
pub mod topology;
