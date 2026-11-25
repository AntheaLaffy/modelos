// SPDX-License-Identifier: MIT
//! C365 access notifications and attribution to retained KV mappings.
//! Fields follow NVIDIA clc365.h and the UVM Turing/Blackwell access-counter
//! path. The caller supplies the actual RM buffer registers and granularity;
//! no support flag, register offset or threshold is inferred from a GPU name.
use super::{fault::Binding, notification::DmaRing, page_tables::Mapping};
use crate::resources::{Error, ObjectId, Result};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    pub address: u64,
    pub instance: u64,
    pub subregions: u32,
    pub tag: u32,
    pub engine: u16,
    pub count: u16,
    pub bank: u8,
    pub aperture: u8,
    pub instance_aperture: u8,
    pub peer: u8,
    pub physical: bool,
}
pub fn decode(words: [u32; 8]) -> Result<Event> {
    if words[7] & (1 << 31) == 0 || words[0] & 1 == 0 || !matches!((words[0] >> 10) & 3, 0 | 2 | 3)
    {
        return Err(Error::Invalid);
    }
    Ok(Event {
        address: (words[3] as u64) << 32 | words[2] as u64,
        instance: (words[1] as u64) << 32 | (words[0] & !4095) as u64,
        subregions: words[4],
        tag: words[5] & 0xfffff,
        engine: ((words[7] >> 20) & 511) as u16,
        count: words[6] as u16,
        bank: ((words[0] >> 2) & 15) as u8,
        aperture: ((words[0] >> 8) & 3) as u8,
        instance_aperture: ((words[0] >> 10) & 3) as u8,
        peer: (words[7] & 7) as u8,
        physical: words[0] & 2 != 0,
    })
}
#[derive(Clone, Copy)]
pub struct Registers {
    pub get: u64,
    pub put: u64,
    pub index_mask: u32,
    pub error_mask: u32,
}
/// Access counter 0's notify buffer on GB100: NVIDIA's published
/// `blackwell/gb100/dev_vm.h` puts `ACCESS_COUNTER_NOTIFY_BUFFER_{LO,HI,SIZE,
/// GET,PUT,INFO}` at 0x3108 to 0x311C of the VF register interface, which
/// BAR0 maps at its full physical offset 0xB80000 (the fault ring at 0x3020
/// is the same block). GET and PUT are entry indices in bits 11:0.
pub const GB100: Registers = Registers {
    get: 0xb83114,
    put: 0xb83118,
    index_mask: 0xfff,
    error_mask: 0,
};
/// Counter 0's actual VF CONFIG word, from GB100's published dev_vm.h.
const CONFIG: u64 = 0xb83100;
/// Observed configuration only. It proves neither channel identity nor a
/// counter-clear/notification epoch; those remain the attribution owner's job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Configuration(u32);
impl Configuration {
    pub fn raw(self) -> u32 {
        self.0
    }
    pub fn mimc_granule_bytes(self) -> u64 {
        Self::granule((self.0 >> 16) & 3)
    }
    pub fn momc_granule_bytes(self) -> u64 {
        Self::granule((self.0 >> 18) & 3)
    }
    pub fn gva_notifications(self) -> bool {
        self.0 & (1 << 20) != 0
    }
    fn granule(field: u32) -> u64 {
        match field {
            0 => 64 << 10,
            1 => 2 << 20,
            2 => 16 << 20,
            _ => 16 << 30,
        }
    }
}
const NOTIFY_LO: u64 = 0xb83108;
const NOTIFY_HI: u64 = 0xb8310c;
const NOTIFY_SIZE: u64 = 0xb83110;
/// `NOTIFY_BUFFER_INFO`: bit 1 (PUSHED) is set once every notification write
/// the counter issued has landed.
pub const NOTIFY_INFO: u64 = 0xb8311c;
/// Entries the GB100 notify buffer holds (`NOTIFY_BUFFER_SIZE_HW_ENTRIES`).
pub const GB100_ENTRIES: usize = 4096;
/// Point access counter 0's notify buffer at `physical` (32-byte entries,
/// `GB100_ENTRIES` of them, 4 KiB aligned) and enable it, starting empty at
/// the counter's own PUT. The register order is base, then GET, then
/// enable, so no notification lands before its slot is ours.
/// # Safety
/// `words` is that physical memory, coherent and pinned through `stop` and
/// `release`; `io` is the same GPU's BAR0 port, serialized with its MMU.
pub unsafe fn program<'a>(
    words: &'a mut [[u32; 8]],
    physical: u64,
    io: &mut impl Io,
) -> core::result::Result<Buffer<'a>, (Error, &'a mut [[u32; 8]])> {
    if words.len() != GB100_ENTRIES || physical == 0 || physical & 4095 != 0 || physical >> 52 != 0
    {
        return Err((Error::Invalid, words));
    }
    // Observation failure stays absence; it must not change the original
    // optional notify-buffer programming or substitute a default granule.
    let configuration = io.read32(CONFIG).ok().map(Configuration);
    let step = (|| -> Result<u32> {
        if io.read32(NOTIFY_SIZE)? & 0x1fff != GB100_ENTRIES as u32 {
            return Err(Error::Invalid);
        }
        io.write32(NOTIFY_HI, (physical >> 32) as u32)?;
        io.write32(NOTIFY_LO, physical as u32 & !0xfff)?;
        let put = io.read32(GB100.put)? & GB100.index_mask;
        io.write32(GB100.get, put)?;
        io.write32(NOTIFY_LO, physical as u32 & !0xfff | 1)?;
        Ok(put)
    })();
    match step {
        Ok(get) => Buffer::inherit(words, get as usize, GB100).map(|mut buffer| {
            buffer.configuration = configuration;
            buffer.physical = Some(physical);
            buffer
        }),
        Err(error) => Err((error, words)),
    }
}
/// Turn access counter 0's notifications off; `NOTIFY_INFO` then says when
/// the last write landed.
pub fn disable(io: &mut impl Io) -> Result<()> {
    let lo = io.read32(NOTIFY_LO)?;
    io.write32(NOTIFY_LO, lo & !1)
}
pub trait Io {
    fn read32(&mut self, offset: u64) -> Result<u32>;
    fn write32(&mut self, offset: u64, value: u32) -> Result<()>;
    fn disable_counter(&mut self) -> Result<()>;
    fn counter_dma_stopped(&mut self) -> Result<bool>;
}
/// Ring and source device remain owned independently of compute work. A GET
/// acknowledgement releases a notification slot, not the hardware counter.
pub struct Buffer<'a> {
    ring: DmaRing<'a>,
    registers: Registers,
    configuration: Option<Configuration>,
    physical: Option<u64>,
    stopping: bool,
    stopped: bool,
}
impl<'a> Buffer<'a> {
    /// # Safety
    /// Actual C365 RM buffer/register descriptor, exclusive handed-off polling
    /// ownership with interrupts disabled, and coherent pinned Object bytes.
    /// The original device and storage are retained through stop/DMA drain.
    pub unsafe fn inherit(
        words: &'a mut [[u32; 8]],
        get: usize,
        registers: Registers,
    ) -> core::result::Result<Self, (Error, &'a mut [[u32; 8]])> {
        if registers.get == registers.put
            || (registers.get | registers.put) & 3 != 0
            || registers.index_mask == 0
            || registers.index_mask & registers.error_mask != 0
            || !((registers.index_mask as u64) + 1).is_power_of_two()
            || words.len() as u64 > registers.index_mask as u64 + 1
        {
            return Err((Error::Invalid, words));
        }
        Ok(Self {
            ring: DmaRing::bind(words, get)?,
            registers,
            configuration: None,
            physical: None,
            stopping: false,
            stopped: false,
        })
    }
    /// Actual program-time readback. A legacy inherited buffer has no value;
    /// neither metadata nor the GPU's name selects a sampling granule.
    pub fn configuration(&self) -> Option<Configuration> {
        self.configuration
    }
    pub fn pending(&self) -> Option<[u32; 8]> {
        self.ring.pending()
    }
    pub fn poll(&mut self, io: &mut impl Io) -> Result<Option<Event>> {
        if self.stopping || self.stopped {
            return Err(Error::Busy);
        }
        let r = self.registers;
        let result = (|| {
            let put = io.read32(r.put)?;
            let Some(words) = self.ring.peek(put, r.index_mask, r.error_mask)? else {
                return Ok(None);
            };
            let event = decode(words)?;
            self.ring.acknowledge(|get| {
                io.write32(r.get, get)?;
                if io.read32(r.get)? & r.index_mask != get {
                    return Err(Error::Uncertain);
                }
                Ok(())
            })?;
            Ok(Some(event))
        })();
        if result.is_err() {
            self.ring.hold();
        }
        result
    }
    pub fn stop(&mut self, io: &mut impl Io) -> Result<bool> {
        if self.stopped {
            return Ok(true);
        }
        if !self.stopping {
            if let Err(error) = io.disable_counter() {
                self.ring.hold();
                return Err(error);
            }
            self.stopping = true;
        }
        if io.counter_dma_stopped()? {
            self.stopped = true;
        }
        Ok(self.stopped)
    }
    /// Reuse this same physical ring after a clear Step and notification DMA
    /// drainage. No storage/channel is replaced and no old VALID bit survives.
    /// # Safety
    /// The original privileged clear Step fenced after stop. Serialized owner
    /// excludes mapping reuse/config writers through the new epoch publication.
    pub unsafe fn restart(&mut self, io: &mut impl Io) -> Result<()> {
        if !self.stopped {
            return Err(Error::Busy);
        }
        let physical = self.physical.ok_or(Error::Invalid)?;
        let put = (io.read32(self.registers.put)? & self.registers.index_mask) as usize;
        self.ring.reset(put)?;
        self.configuration = io.read32(CONFIG).ok().map(Configuration);
        // An uncertain enable cannot leave release() claiming stopped DMA.
        self.stopping = true;
        self.stopped = false;
        let result = (|| {
            io.write32(self.registers.get, put as u32)?;
            if io.read32(self.registers.get)? & self.registers.index_mask != put as u32 {
                return Err(Error::Uncertain);
            }
            io.write32(NOTIFY_LO, physical as u32 & !4095 | 1)?;
            Ok(())
        })();
        if let Err(error) = result {
            self.ring.hold();
            return Err(error);
        }
        self.stopping = false;
        Ok(())
    }
    pub fn release(self) -> core::result::Result<&'a mut [[u32; 8]], Self> {
        if self.stopped {
            Ok(self.ring.into_storage())
        } else {
            Err(self)
        }
    }
}
/// A complete sampled granule attributed to one retained Mapping. Memory or
/// Engine decides whether its Object is KV and records placement-version data.
/// The device mechanism never imports residency policy or mutates a usage row.
pub struct Observation<'a> {
    mapping: &'a Mapping,
    count: u16,
    subregions: u32,
}
impl<'a> Observation<'a> {
    pub fn object(&self) -> ObjectId {
        self.mapping.object()
    }
    pub fn mapping(&self) -> &'a Mapping {
        self.mapping
    }
    pub fn count(&self) -> u16 {
        self.count
    }
    pub fn subregions(&self) -> u32 {
        self.subregions
    }
}
/// The VA granule `[start, end)` a sample names, when it is a virtual
/// notification of this binding's instance; None for any other sample.
pub fn sampled(event: Event, binding: &Binding, granule: u64) -> Result<Option<(u64, u64)>> {
    binding.validate()?;
    if !granule.is_power_of_two() || granule < 4096 {
        return Err(Error::Invalid);
    }
    if event.physical
        || binding.roots == 0
        || event.instance != binding.instance
        || event.instance_aperture as u32 != binding.aperture
    {
        return Ok(None);
    }
    let start = event.address & !(granule - 1);
    let end = start.checked_add(granule).ok_or(Error::Invalid)?;
    Ok(Some((start, end)))
}
/// # Safety
/// Binding and mappings belong to the same retained channel/PDB. Before any
/// mapping/version change, drain old notifications and fence the actual clear;
/// GVA notifications contain no Object epoch. This does not qualify a device.
pub unsafe fn attribute<'a>(
    event: Event,
    binding: &Binding,
    granule: u64,
    mappings: &[&'a Mapping],
) -> Result<Option<Observation<'a>>> {
    let Some((start, end)) = sampled(event, binding, granule)? else {
        return Ok(None);
    };
    let mut selected = None;
    for map in mappings {
        let map_end = map
            .virtual_address()
            .checked_add(map.bytes())
            .ok_or(Error::Invalid)?;
        if start < map_end && map.virtual_address() < end {
            if selected.is_some() || start < map.virtual_address() || end > map_end {
                return Err(Error::Invalid);
            }
            selected = Some(*map);
        }
    }
    Ok(selected.map(|mapping| Observation {
        mapping,
        count: event.count,
        subregions: event.subregions,
    }))
}
/// Original host MEM_OP_A..D counter clear. This is command encoding, not
/// submission or completion. Owner must select an actual privileged channel,
/// serialize required clear types, and retain it through a SYS release. GB100
/// multi-buffer all-clear selection belongs to its actual capability receipt.
pub fn clear(event: Option<Event>) -> Result<[u32; 5]> {
    let (tag, mode) = match event {
        None => (0, 2),
        Some(event) => {
            if event.bank > 15 || event.tag > 0xfffff {
                return Err(Error::Invalid);
            }
            (event.tag, 3 | ((event.bank as u32) << 3))
        }
    };
    Ok([0x2004000a, 0, 0, tag, (0x16 << 27) | mode])
}
#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Default)]
    struct Port {
        get: u32,
        put: u32,
        failed: bool,
        disabled: bool,
        drained: bool,
    }
    impl Io for Port {
        fn read32(&mut self, at: u64) -> Result<u32> {
            match at {
                0x10 => Ok(self.get),
                0x14 => Ok(self.put),
                _ => Err(Error::Invalid),
            }
        }
        fn write32(&mut self, at: u64, value: u32) -> Result<()> {
            if at != 0x10 {
                return Err(Error::Invalid);
            }
            if self.failed {
                return Err(Error::Uncertain);
            }
            self.get = value;
            Ok(())
        }
        fn disable_counter(&mut self) -> Result<()> {
            self.disabled = true;
            Ok(())
        }
        fn counter_dma_stopped(&mut self) -> Result<bool> {
            Ok(self.disabled && self.drained)
        }
    }
    #[test]
    fn inherited_registers_acknowledge_only_complete_notifications_and_retain_errors() {
        unsafe {
            let mut words = [[0u32; 8]; 2];
            words[0] = [1 | (2 << 10), 1, 0x200000, 0, 3, 5, 7, 1 << 31];
            let config = Registers {
                get: 0x10,
                put: 0x14,
                index_mask: 3,
                error_mask: 0xc0000000,
            };
            let mut buffer = Buffer::inherit(&mut words, 0, config)
                .map_err(|e| e.0)
                .unwrap();
            let mut port = Port::default();
            port.failed = true;
            assert_eq!(buffer.poll(&mut port), Err(Error::Uncertain));
            assert_eq!(buffer.pending().unwrap()[6], 7);
            port.failed = false;
            assert_eq!(buffer.poll(&mut port), Err(Error::Uncertain));
            assert!(!buffer.stop(&mut port).unwrap());
            buffer = match buffer.release() {
                Err(held) => held,
                Ok(_) => panic!("counter DMA still live"),
            };
            port.drained = true;
            assert!(buffer.stop(&mut port).unwrap());
            assert!(buffer.release().is_ok());
        }
    }
    #[derive(Default)]
    struct Gb100 {
        writes: std::vec::Vec<(u64, u32)>,
        put: u32,
        size: u32,
        configuration: Option<u32>,
        get: u32,
        drained: bool,
        fail_enable: bool,
    }
    impl Io for Gb100 {
        fn read32(&mut self, at: u64) -> Result<u32> {
            match at {
                CONFIG => self.configuration.ok_or(Error::Uncertain),
                0xb83114 => Ok(self.get),
                0xb83110 => Ok(self.size),
                0xb83118 => Ok(self.put),
                0xb83108 => Ok(self
                    .writes
                    .iter()
                    .rev()
                    .find(|w| w.0 == at)
                    .map_or(0, |w| w.1)),
                _ => Err(Error::Invalid),
            }
        }
        fn write32(&mut self, at: u64, value: u32) -> Result<()> {
            if at == NOTIFY_LO && value & 1 != 0 && self.fail_enable {
                return Err(Error::Uncertain);
            }
            if at == GB100.get {
                self.get = value;
            }
            self.writes.push((at, value));
            Ok(())
        }
        fn disable_counter(&mut self) -> Result<()> {
            disable(self)
        }
        fn counter_dma_stopped(&mut self) -> Result<bool> {
            Ok(self.drained)
        }
    }
    extern crate std;
    #[test]
    fn gb100_notify_buffer_is_based_then_started_at_put_then_enabled() {
        unsafe {
            let mut words = std::vec![[0u32;8];GB100_ENTRIES];
            let mut io = Gb100 {
                put: 7,
                size: 4096,
                configuration: Some((2 << 16) | (1 << 18) | (1 << 20) | (1 << 31) | 128),
                ..Gb100::default()
            };
            let buffer = program(&mut words, 0x12_3456_7000, &mut io)
                .map_err(|e| e.0)
                .unwrap();
            assert_eq!(
                io.writes,
                [
                    (0xb8310c, 0x12),
                    (0xb83108, 0x34567000),
                    (0xb83114, 7),
                    (0xb83108, 0x34567001)
                ]
            );
            let configuration = buffer.configuration().unwrap();
            assert_eq!(
                configuration.raw(),
                (2 << 16) | (1 << 18) | (1 << 20) | (1 << 31) | 128
            );
            assert_eq!(configuration.mimc_granule_bytes(), 16 << 20);
            assert_eq!(configuration.momc_granule_bytes(), 2 << 20);
            assert!(configuration.gva_notifications());
            drop(buffer);
            let mut missing = std::vec![[0u32;8];GB100_ENTRIES];
            let mut unknown = Gb100 {
                size: 4096,
                ..Gb100::default()
            };
            let missing = program(&mut missing, 0x7000, &mut unknown)
                .map_err(|e| e.0)
                .unwrap();
            assert_eq!(missing.configuration(), None);
            assert_eq!(unknown.writes.last(), Some(&(0xb83108, 0x7001)));
            let mut small = std::vec![[0u32;8];GB100_ENTRIES];
            let mut io = Gb100 {
                size: 2048,
                ..Gb100::default()
            };
            assert_eq!(
                program(&mut small, 0x1000, &mut io).err().map(|e| e.0),
                Some(Error::Invalid)
            );
            assert!(io.writes.is_empty());
            let mut io = Gb100 {
                size: 4096,
                ..Gb100::default()
            };
            let mut odd = std::vec![[0u32;8];GB100_ENTRIES];
            assert_eq!(
                program(&mut odd, 0x1800, &mut io).err().map(|e| e.0),
                Some(Error::Invalid)
            );
            let mut io = Gb100 {
                size: 4096,
                ..Gb100::default()
            };
            io.writes.push((0xb83108, 0x5001));
            disable(&mut io).unwrap();
            assert_eq!(io.writes.last(), Some(&(0xb83108, 0x5000)));
        }
    }
    #[test]
    fn the_same_ring_restarts_only_after_disable_and_dma_drain_and_keeps_uncertain_enable_owned() {
        unsafe {
            let mut words = std::vec![[0u32;8];GB100_ENTRIES];
            let raw = words.as_mut_ptr();
            let mut io = Gb100 {
                size: 4096,
                configuration: Some(1 << 16),
                ..Gb100::default()
            };
            let mut buffer = program(&mut words, 0x7000, &mut io)
                .map_err(|e| e.0)
                .unwrap();
            raw.add(1).write([1, 0, 0x200000, 0, 3, 5, 99, 1 << 31]);
            io.put = 2;
            assert!(!buffer.stop(&mut io).unwrap());
            assert_eq!(buffer.restart(&mut io), Err(Error::Busy));
            assert_ne!((*raw.add(1))[7], 0);
            io.drained = true;
            assert!(buffer.stop(&mut io).unwrap());
            // The caller's original clear Step fenced here (emulated).
            buffer.restart(&mut io).unwrap();
            assert_eq!(buffer.ring.get(), 2);
            assert_eq!((*raw.add(1))[7], 0);
            assert_eq!(buffer.poll(&mut io), Ok(None));
            assert!(buffer.stop(&mut io).unwrap());
            io.fail_enable = true;
            assert_eq!(buffer.restart(&mut io), Err(Error::Uncertain));
            assert!(
                buffer.release().is_err(),
                "uncertain enable cannot free live DMA storage"
            );
        }
    }

    #[test]
    fn original_packet_fields_and_privileged_clear_operands_are_preserved() {
        let words = [
            0xdeadb800 | 1 | (7 << 2) | (2 << 8),
            0x12,
            0x34567000,
            0x23,
            0xf03,
            0xabcde,
            321,
            0x80000000 | (47 << 20) | 5,
        ];
        let event = decode(words).unwrap();
        assert_eq!(event.address, 0x2334567000);
        assert_eq!(event.instance, 0x12deadb000);
        assert_eq!(event.instance_aperture, 2);
        assert_eq!(
            (
                event.bank,
                event.aperture,
                event.peer,
                event.engine,
                event.count,
                event.subregions,
                event.tag
            ),
            (7, 2, 5, 47, 321, 0xf03, 0xabcde)
        );
        assert_eq!(
            clear(Some(event)).unwrap(),
            [0x2004000a, 0, 0, 0xabcde, (0x16 << 27) | 3 | (7 << 3)]
        );
        assert_eq!(
            clear(None).unwrap(),
            [0x2004000a, 0, 0, 0, (0x16 << 27) | 2]
        );
        let mut cpu = words;
        cpu[0] &= !1;
        assert_eq!(decode(cpu), Err(Error::Invalid));
    }
}

#[cfg(test)]
#[test]
fn observed_counter_fields_preserve_distinct_mimc_and_momc_granules() {
    for (field, bytes) in [(0, 64 << 10), (1, 2 << 20), (2, 16 << 20), (3, 16 << 30)] {
        let configuration = Configuration((field << 16) | (((field + 1) & 3) << 18));
        assert_eq!(configuration.mimc_granule_bytes(), bytes);
        assert!(!configuration.gva_notifications());
        assert_ne!(
            configuration.mimc_granule_bytes(),
            configuration.momc_granule_bytes()
        );
    }
}

/// Original ACCESS_COUNTER_CLR(all), WFI, SYS MEMBAR and host semaphore
/// release (UVM turing_host/hopper_host). No compute kernel or CE transfer.
/// Caller retains a genuinely privileged channel and signal Mapping to fence.
pub fn clear_program(release: u64, value: u32) -> Result<[u32; 18]> {
    if release == 0 || release & 3 != 0 || release >= 1 << 57 || value == 0 {
        return Err(Error::Invalid);
    }
    let mut words = [0; 18];
    words[..5].copy_from_slice(&clear(None)?);
    words[5..7].copy_from_slice(&[0x2001001e, 0]); // WFI, current VEID
    words[7..12].copy_from_slice(&[0x2004000a, 0, 0, 0, 5 << 27]); // SYS membar
    words[12..].copy_from_slice(&[
        0x20050017,
        release as u32,
        (release >> 32) as u32,
        value,
        0,
        1,
    ]);
    Ok(words)
}

#[cfg(test)]
#[test]
fn clear_has_the_original_host_wfi_sys_membar_then_one_release() {
    let words = clear_program(0x1234567800, 17).unwrap();
    assert_eq!(&words[..5], &clear(None).unwrap());
    assert_eq!(&words[5..7], &[0x2001001e, 0]);
    assert_eq!(&words[7..12], &[0x2004000a, 0, 0, 0, 5 << 27]);
    assert_eq!(&words[12..], &[0x20050017, 0x34567800, 0x12, 17, 0, 1]);
    assert!(clear_program(0, 1).is_err());
    assert!(clear_program(1 << 57, 1).is_err());
}
