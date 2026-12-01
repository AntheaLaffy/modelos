// SPDX-License-Identifier: MIT
//! The GPU's own notifications, serviced every owner pass: the replayable
//! fault ring (C369, `gpu::fault_buffer`) and access counter 0's notify
//! buffer (C365, `gpu::access`), both over the domain MMU's BAR0 port.
//!
//! A fault is drained, decoded, reported and handed to the owner, which
//! places it in the KV tail its Instance declared
//! (`page_tables::demand::Tail`); outside a declared tail the fault stays
//! the Step's own failure, which its fence deadline reports. An access
//! notification is drained and counted, so the hot spans the counters name
//! reach the policy's tables.
use crate::{
    gpu::{
        access,
        fault::Fault,
        fault_buffer::{self, FaultBuffer, Progress},
    },
    memory::{Error, Result},
    platform::mmio::Registers,
    memory::{CoherentRam, MemoryRegion},
};
use core::sync::atomic::{fence, Ordering};

/// The replayable fault ring's entries: 32 KiB.
const FAULT_ENTRIES: usize = 1024;
/// The most entries one pass drains from each ring, so a pass stays bounded.
pub const PER_PASS: usize = 64;
/// What the rings reported since the domain came up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub faults: u64,
    pub notifications: u64,
    pub accesses: u64,
    pub last_fault: Option<Fault>,
    /// Program-time CONFIG readback. Unknown remains absent and cannot supply
    /// an attribution granule or a notification epoch.
    pub counter_configuration: Option<access::Configuration>,
}

/// Both rings and the RAM they live in, kept for the domain's life: a ring
/// the device may still write is never freed.
pub struct Events {
    _fault_ring: MemoryRegion<CoherentRam>,
    faults: Option<FaultBuffer<'static>>,
    _counter_ring: Option<MemoryRegion<CoherentRam>>,
    counters: Option<access::Buffer<'static>>,
    counts: Counts,
    /// Whether the fault ring's coming up was reported.
    reported: bool,
}
impl Events {
    /// Allocate both rings and hand them to the device: the fault ring comes
    /// up over the next passes (`FaultBuffer::progress`), the counter buffer
    /// at once. A counter buffer the device refuses leaves the fault ring.
    /// # Safety
    /// `port` is the domain MMU's own BAR0 port, serialized with it.
    pub unsafe fn start(port: &mut impl Registers) -> Result<Self> {
        let fault_ring = ring(FAULT_ENTRIES)?;
        let words =
            core::slice::from_raw_parts_mut(fault_ring.pointer().cast::<[u32; 8]>(), FAULT_ENTRIES);
        let faults =
            FaultBuffer::bind(words, fault_ring.physical().address).map_err(|(error, _)| error)?;
        let mut events = Self {
            _fault_ring: fault_ring,
            faults: Some(faults),
            _counter_ring: None,
            counters: None,
            counts: Counts::default(),
            reported: false,
        };
        let counter_ring = ring(access::GB100_ENTRIES)?;
        let words = core::slice::from_raw_parts_mut(
            counter_ring.pointer().cast::<[u32; 8]>(),
            access::GB100_ENTRIES,
        );
        let physical = counter_ring.physical().address;
        events._counter_ring = Some(counter_ring);
        match access::program(words, physical, port) {
            Ok(buffer) => {
                events.counts.counter_configuration = buffer.configuration();
                events.counters = Some(buffer);
                crate::log::note(b"ROLE_GPU_EVENTS access_counters_programmed", &[]);
            }
            Err((_error, _)) => {
                crate::log::note(b"ROLE_GPU_EVENTS access_counters_refused", &[]);
            }
        }
        Ok(events)
    }
    /// Notification producer only; fault service keeps its original lifecycle.
    pub fn pause(&mut self, port: &mut impl Registers) -> Result<bool> {
        match self.counters.as_mut() {
            Some(buffer) => buffer.stop(port),
            None => Ok(false),
        }
    }
    /// # Safety
    /// The real privileged clear Step fenced after notification DMA stopped.
    pub unsafe fn restart(&mut self, port: &mut impl Registers) -> Result<()> {
        let buffer = self.counters.as_mut().ok_or(Error::Invalid)?;
        buffer.restart(port)?;
        self.counts.counter_configuration = buffer.configuration();
        Ok(())
    }
    /// One bounded action a pass: bring the fault ring up, then drain up to
    /// `PER_PASS` entries from each ring. Each fault is reported and handed
    /// to `faulted`, where a declared demand range can place it.
    pub fn service(
        &mut self,
        port: &mut impl Registers,
        mut observed: impl FnMut(access::Event, Option<access::Configuration>),
        mut faulted: impl FnMut(Fault),
    ) -> Counts {
        if let Some(faults) = self.faults.as_mut() {
            match faults.progress(port) {
                Ok(Progress::Live) => {
                    if !self.reported {
                        self.reported = true;
                        crate::log::note(b"ROLE_GPU_EVENTS fault_ring_live", &[]);
                    }
                    for _ in 0..PER_PASS {
                        match faults.poll(port) {
                            Ok(Some(fault)) => {
                                self.counts.faults += 1;
                                self.counts.last_fault = Some(fault);
                                report(&fault);
                                faulted(fault);
                            }
                            Ok(None) => break,
                            Err(_) => {
                                crate::log::note(b"ROLE_GPU_EVENTS fault_ring_held", &[]);
                                break;
                            }
                        }
                    }
                }
                Ok(_) => {}
                Err(_) => {
                    if !self.reported {
                        self.reported = true;
                        crate::log::note(b"ROLE_GPU_EVENTS fault_ring_refused", &[]);
                    }
                }
            }
        }
        if let Some(counters) = self.counters.as_mut() {
            for _ in 0..PER_PASS {
                match counters.poll(port) {
                    Ok(Some(event)) => {
                        self.counts.notifications += 1;
                        self.counts.accesses += u64::from(event.count);
                        observed(event, counters.configuration());
                    }
                    Ok(None) => break,
                    Err(_) => break,
                }
            }
        }
        self.counts
    }
}
/// Zeroed coherent RAM for `entries` 32-byte entries, page aligned.
unsafe fn ring(entries: usize) -> Result<MemoryRegion<CoherentRam>> {
    let bytes = (entries as u64).checked_mul(32).ok_or(Error::Capacity)?;
    let buffer = MemoryRegion::allocate(4, bytes, 4096)?;
    core::ptr::write_bytes(buffer.pointer(), 0, bytes as usize);
    fence(Ordering::SeqCst);
    Ok(buffer)
}
fn report(fault: &Fault) {
    crate::log::note(
        b"ROLE_GPU_FAULT address=",
        &[
            (b"", fault.address),
            (b" instance=", fault.instance),
            (b" info=", u64::from(fault.info)),
            (b" engine=", u64::from(fault.engine)),
        ],
    );
}
