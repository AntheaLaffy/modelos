// SPDX-License-Identifier: MIT
//! Execute the existing producer tape as one Engine Op. Each poll advances one
//! operation or at most 4 KiB of a store/copy. No sleep, allocation, recorded RX
//! injection, independent owner loop or model-Ready shortcut exists here.
use super::{
    domain::{Domain, Trace},
    record, Context, Contexts,
};
use crate::{
    engine::{Completion, Device, Op, Posted, Status, Step, Ticket},
    gpu::{
        self,
        execution::Key,
        gsp::{Frame, Received},
    },
    Work,
};
use gpu::{Error, Result};
const CHUNK: usize = 4096;
fn w32(b: &[u8], n: usize) -> u32 {
    u32::from_le_bytes(b[n..n + 4].try_into().unwrap())
}
fn w64(b: &[u8], n: usize) -> u64 {
    u64::from_le_bytes(b[n..n + 8].try_into().unwrap())
}
/// The physical space selected by the ORIGINAL operation, not a placement policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Ram,
    Vram,
    PhysicalBarOrRam,
    Bar,
}
/// Metadata-only range admission. This may not issue device writes or consume
/// read-once ports. Every range must refer to its same retained actual owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Memory {
        space: Space,
        address: u64,
        bytes: u64,
    },
    Register(u64),
    Pci {
        bdf: u64,
        offset: u64,
        width: u64,
    },
}
/// Actual bootstrap ports. No default/no-op implementation is supplied.
/// # Safety
/// Implementations retain the SAME charged RAM Objects/pins, actual PCI/BAR
/// mappings, firmware ring and exclusive GPU/reset owner through completion or
/// ACTUAL reset. Errors after possible publication keep those owners; dropping
/// this value may not free/reuse DMA storage. `admit` checks only metadata and
/// excludes undeclared RAM, stale generations and aliases of kernel storage.
/// Memory reads/writes/flushes use real coherence; GSP uses the existing sole
/// gsp::Queue and its live RX, never an expected reply passed by the executor.
/// `realtime_ns` is an actual wall-clock sample, not elapsed uptime or tape time.
/// All operations are bounded; Busy accepts nothing, with no hidden wait loop.
pub unsafe trait Hardware {
    /// Check retained ranges/identity without issuing hardware operations.
    fn admit(&self, access: Access) -> Result<()>;
    /// One actual BAR0 register read; never a hidden retry.
    fn read32(&mut self, offset: u64) -> Result<u32>;
    /// One ordered actual BAR0 write; failure may leave ownership unknown.
    fn write32(&mut self, offset: u64, value: u32) -> Result<()>;
    /// Bounded physical read from the admitted original owner.
    fn read(&mut self, space: Space, address: u64, out: &mut [u8]) -> Result<()>;
    /// Bounded physical write to the admitted original owner.
    fn write(&mut self, space: Space, address: u64, bytes: &[u8]) -> Result<()>;
    /// Actual RAM cache publication and device visibility ordering.
    fn flush(&mut self, address: u64, bytes: u64) -> Result<()>;
    /// Exact-width config cycle on the admitted actual function.
    fn pci_write(&mut self, bdf: u64, offset: u64, width: u64, value: u64) -> Result<()>;
    /// Live wall-clock sample used by the original secure-clock offset.
    fn realtime_ns(&mut self) -> Result<u64>;
    /// Publish through the sole live GSP Queue; Busy must accept nothing.
    fn gsp_post(&mut self, ring: u64, frame: Frame<'_>) -> Result<()>;
    /// Receive actual DMA bytes through that same Queue, without expected data.
    fn gsp_receive(&mut self, ring: u64, out: &mut [u8]) -> Result<Option<Received>>;
}
/// Original physical/VA owner placement, validated against ACTUAL GPU capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Owner {
    words: [u64; 8],
}
impl Owner {
    fn parse(p: &[u8]) -> Result<Self> {
        if p.len() != 64 {
            return Err(Error::Invalid);
        }
        let mut w = [0; 8];
        for (i, v) in w.iter_mut().enumerate() {
            *v = w64(p, i * 8);
        }
        if w[0] != 1
            || w[2] == 0
            || w[4] == 0
            || (w[1] | w[2] | w[3] | w[4]) & 4095 != 0
            || w[1].checked_add(w[2]).is_none()
            || w[3] >= 1 << 57
            || w[4] > (1 << 57) - w[3]
            || w[5..].iter().any(|v| *v == 0 || *v > u32::MAX as u64)
        {
            return Err(Error::Invalid);
        }
        Ok(Self { words: w })
    }
    /// Actual physical VRAM allocation, separate from virtual scope.
    pub fn vram(&self) -> crate::resources::Range {
        crate::resources::Range {
            address: self.words[1],
            bytes: self.words[2],
        }
    }
    /// Original placement constructor's channel handle, not the OS runlist ID.
    pub fn channel(&self) -> u32 {
        self.words[7] as u32
    }
}
/// Fully checked immutable tape; owns no hardware readiness or physical memory.
pub struct Program<'a> {
    tape: &'a [u8],
    contexts: Contexts<'a>,
    tx: usize,
    rx: usize,
    owner: Owner,
    domain: Domain,
    root: (u64, u64),
    hardware: Option<super::hardware::Facts>,
}
impl<'a> Program<'a> {
    /// Reject malformed/unsupported operations BEFORE a device can mutate RAM
    /// or hardware. Old diagnostic op21/22 and unimplemented optional32 fail;
    /// no opcode is silently ignored. Original count/shape is read from tape.
    pub fn parse(tape: &'a [u8]) -> Result<Self> {
        let contexts = Contexts::parse(tape)?;
        let (mut at, mut tx, mut rx) = (0, 0, 0);
        let (mut owner, mut domain, mut root) = (None, None, None);
        let mut hardware = None;
        let (mut ready, mut ended, mut timer, mut ring) = (false, false, false, false);
        while at < tape.len() {
            let (k, a, v, p, next) = record(tape, at)?;
            if ended || ready && k != 0 {
                return Err(Error::Invalid);
            }
            match k {
                33 => {
                    if at != 0 || hardware.is_some() || a != 0 || v != 0 {
                        return Err(Error::Invalid);
                    }
                    hardware = Some(super::hardware::Facts::parse(p)?);
                }
                0 => {
                    if !ready || next != tape.len() || !p.is_empty() || a != 0 || v != 0 {
                        return Err(Error::Invalid);
                    }
                    ended = true;
                }
                1 | 2 | 7 | 17 => {
                    if !p.is_empty() || a & 3 != 0 || v > u32::MAX as u64 {
                        return Err(Error::Invalid);
                    }
                }
                3 | 13 | 23 => {
                    if p.is_empty() || a.checked_add(p.len() as u64).is_none() {
                        return Err(Error::Invalid);
                    }
                    if k == 3 && p.len() == gpu::gsp::RING_BYTES {
                        if ring || a & 4095 != 0 {
                            return Err(Error::Invalid);
                        }
                        ring = true;
                    }
                }
                4 | 10 => {
                    if !ring {
                        return Err(Error::Missing);
                    }
                    let (kind, payload, bytes) = if k == 10 {
                        let f = Frame::parse(p)?;
                        if a != f.kind() as u64 {
                            return Err(Error::Invalid);
                        }
                        (f.kind(), &p[24..24 + f.payload().len()], p.len())
                    } else {
                        if !matches!(a, 0x25 | 0x26) || p.is_empty() {
                            return Err(Error::Invalid);
                        }
                        (a as u8, p, (p.len() + 24).div_ceil(4096) * 4096)
                    };
                    if bytes > gpu::gsp::SLOTS as usize * 4096
                        || kind == 0x26 && payload.len() == 2296 && !timer
                    {
                        return Err(Error::Invalid);
                    }
                    if kind == 0x25 && payload.len() >= 32 && w32(payload, 24) == u32::MAX {
                        return Err(Error::Bounds);
                    }
                    tx = tx.max(bytes);
                }
                5 => {
                    if !ring
                        || p.is_empty()
                        || p.len() + 24 > gpu::gsp::SLOTS as usize * 4096
                        || a > u8::MAX as u64
                    {
                        return Err(Error::Invalid);
                    }
                    rx = rx.max(p.len());
                }
                6 => {
                    if !p.is_empty() || a != 0 || v != 0 {
                        return Err(Error::Invalid);
                    }
                    timer = true;
                }
                11 => {
                    if p.len() != 16
                        || !matches!(v, 1 | 2 | 4)
                        || a.checked_add(v).is_none_or(|x| x > 4096)
                        || a & (v - 1) != 0
                        || w64(p, 8) > u32::MAX as u64
                        || v < 4 && w64(p, 8) >= 1u64 << (v * 8)
                    {
                        return Err(Error::Invalid);
                    }
                }
                14 => {
                    if !p.is_empty()
                        || !matches!(v, 0xbb0080 | 0xbb0084)
                        || a.checked_add(4).is_none()
                    {
                        return Err(Error::Invalid);
                    }
                }
                16 => {
                    if !p.is_empty() || v == 0 || a.checked_add(v).is_none() {
                        return Err(Error::Invalid);
                    }
                }
                18 => {
                    if !matches!(p.len(), 1 | 2 | 4 | 8) || a & (p.len() as u64 - 1) != 0 {
                        return Err(Error::Invalid);
                    }
                }
                19 => {
                    if !p.is_empty() || !matches!(v, 1 | 2 | 4 | 8) || a & (v - 1) != 0 {
                        return Err(Error::Invalid);
                    }
                }
                20 => {
                    if p.len() != 48 {
                        return Err(Error::Invalid);
                    }
                }
                24 => {
                    if p.len() != 32
                        || w64(p, 8) == 0
                        || w64(p, 16) > 1
                        || w64(p, 24) > 1
                        || a.checked_add(w64(p, 8)).is_none()
                        || w64(p, 0).checked_add(w64(p, 8)).is_none()
                    {
                        return Err(Error::Invalid);
                    }
                }
                27 => {
                    if root.is_some() || !p.is_empty() || a == 0 || a & 4095 != 0 || v > 1 {
                        return Err(Error::Invalid);
                    }
                    root = Some((a, v));
                }
                29 => {
                    if owner.is_some() || a != 0 || v != 0 {
                        return Err(Error::Invalid);
                    }
                    owner = Some(Owner::parse(p)?);
                }
                30 => {
                    let c = Context::parse(p)?;
                    let o = owner.ok_or(Error::Missing)?;
                    if root.is_none()
                        || a != 0
                        || v != 0
                        || contexts.get(0)?.channel() != o.channel()
                    {
                        return Err(Error::Invalid);
                    }
                    let _ = c;
                }
                31 => {
                    let d = Domain::parse(p)?;
                    if domain.is_some() || a != 0 || v != 0 || Some(d.root()) != root {
                        return Err(Error::Invalid);
                    }
                    domain = Some(d);
                }
                28 => {
                    if !p.is_empty()
                        || a != 0
                        || v != 0
                        || contexts.is_empty()
                        || domain.is_none()
                        || owner.is_none()
                        || root.is_none()
                    {
                        return Err(Error::Missing);
                    }
                    ready = true;
                }
                _ => return Err(Error::Unsupported),
            }
            at = next;
        }
        if !ended {
            return Err(Error::Invalid);
        }
        let owner = owner.ok_or(Error::Missing)?;
        let domain = domain.ok_or(Error::Missing)?;
        if contexts.get(0)?.words[1] as u32 != domain.identity().0
            || contexts.get(0)?.words[4] as u32 != domain.identity().1
        {
            return Err(Error::Invalid);
        }
        if let Some(f) = hardware {
            if owner.vram().address + owner.vram().bytes > f.vram_bytes() {
                return Err(Error::Bounds);
            }
            let mut offset = 0;
            while offset < tape.len() {
                let (k, _, _, p, next) = record(tape, offset)?;
                if k == 11 && w64(p, 0) != f.bdf() as u64 {
                    return Err(Error::Invalid);
                }
                offset = next;
            }
        }
        Ok(Self {
            tape,
            contexts,
            tx,
            rx,
            owner,
            domain,
            root: root.unwrap(),
            hardware,
        })
    }
    /// Exact caller-charged TX and RX scratch capacities (bytes).
    pub fn scratch(&self) -> (usize, usize) {
        (self.tx, self.rx)
    }
    /// Dynamic original native queue metadata; still no channel readiness.
    pub fn contexts(&self) -> &Contexts<'a> {
        &self.contexts
    }
    /// Original typed hardware identity, absent on legacy diagnostic tapes.
    /// A real resource factory must refuse absence; it cannot guess a GPU.
    pub fn hardware(&self) -> Option<super::hardware::Facts> {
        self.hardware
    }
    fn admit<H: Hardware>(&self, h: &H) -> Result<()> {
        self.visit_accesses(|a| h.admit(a))
    }
    /// Visit the SAME exact address requirements used by execution admission.
    /// Resource discovery can size its mappings without a fake Hardware port.
    pub fn visit_accesses(&self, mut visit: impl FnMut(Access) -> Result<()>) -> Result<()> {
        let mut at = 0;
        while at < self.tape.len() {
            let (k, a, v, p, next) = record(self.tape, at)?;
            let mut mem = |s, address, bytes| {
                visit(Access::Memory {
                    space: s,
                    address,
                    bytes,
                })
            };
            match k {
                1 | 2 | 7 | 17 => visit(Access::Register(a))?,
                3 => mem(Space::Ram, a, p.len() as u64)?,
                13 => mem(Space::PhysicalBarOrRam, a, p.len() as u64)?,
                23 => mem(Space::Vram, a, p.len() as u64)?,
                6 => {
                    for a in [0x118f58, 0x118f54, 0x118df8, 0x118df4] {
                        visit(Access::Register(a))?;
                    }
                }
                11 => visit(Access::Pci {
                    bdf: w64(p, 0),
                    offset: a,
                    width: v,
                })?,
                14 => {
                    mem(Space::PhysicalBarOrRam, a, 4)?;
                    for a in [0xbb0084, 0xbb0080] {
                        visit(Access::Register(a))?;
                    }
                }
                16 => {
                    mem(Space::Ram, a, v)?;
                    visit(Access::Register(0))?;
                }
                18 => mem(Space::Bar, a, p.len() as u64)?,
                19 => mem(Space::Bar, a, v)?,
                20 => visit(Access::Register(0xb8300c))?,
                24 => {
                    mem(
                        if w64(p, 16) == 1 {
                            Space::Vram
                        } else {
                            Space::Ram
                        },
                        w64(p, 0),
                        w64(p, 8),
                    )?;
                    mem(
                        if w64(p, 24) == 1 {
                            Space::Vram
                        } else {
                            Space::Ram
                        },
                        a,
                        w64(p, 8),
                    )?;
                }
                27 => mem(if v == 1 { Space::Vram } else { Space::Ram }, a, 16)?,
                29 => mem(
                    Space::Vram,
                    self.owner.vram().address,
                    self.owner.vram().bytes,
                )?,
                _ => {}
            }
            at = next;
        }
        for a in [0x110c00, 0x110c04, 0x110c80, 0x110c84, 0xb830b0] {
            visit(Access::Register(a))?;
        }
        Ok(())
    }
}
/// Live reply metadata retained with a refused original operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplyObservation {
    pub kind: u32,
    pub bytes: usize,
    /// First differing payload byte, when both replies contain that byte.
    pub difference: Option<(usize, u8, u8)>,
}
/// The first mechanism refusal before conversion to the shared Device error.
/// Observing it neither drains hardware nor authorizes scratch reclamation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub error: Error,
    pub offset: usize,
    pub part: usize,
    pub kind: u32,
    pub address: u64,
    pub value: u64,
    pub payload_bytes: usize,
    pub reply: Option<ReplyObservation>,
}
/// Existing Step adapter. It owns the real hardware ports and charged scratch;
/// failure after any possible publication quarantines, never reports a fence.
#[must_use = "Keep bootstrap resources through whole Step completion or actual reset"]
pub struct Executor<'a, H: Hardware> {
    program: Program<'a>,
    key: Key,
    hardware: H,
    tx: &'a mut [u8],
    rx: &'a mut [u8],
    copy: &'a mut [u8],
    ticket: Option<Ticket>,
    started: bool,
    uncertain: bool,
    refusal: Option<Refusal>,
    reply: Option<ReplyObservation>,
    complete: bool,
    at: usize,
    part: usize,
    waiting: bool,
    ring: u64,
    timer: Option<u64>,
    clock_pair: Option<(u64, u64)>,
    domain: Trace,
    topology: super::topology::Trace,
    preemption: super::preemption::Trace,
    identities: super::identity::Trace,
    scheduling: super::schedule::Trace,
    next_sequence: u32,
}
impl<'a, H: Hardware> Executor<'a, H> {
    /// Refusal returns every original owner and leaves hardware/scratch intact.
    pub fn new(
        program: Program<'a>,
        key: Key,
        hardware: H,
        tx: &'a mut [u8],
        rx: &'a mut [u8],
        copy: &'a mut [u8],
    ) -> core::result::Result<
        Self,
        (
            Error,
            Program<'a>,
            H,
            &'a mut [u8],
            &'a mut [u8],
            &'a mut [u8],
        ),
    > {
        let valid = if key.program == 0
            || key.bindings == 0
            || key.segment != 0
            || tx.len() < program.tx
            || rx.len() < program.rx
            || copy.len() < CHUNK
        {
            Err(Error::Bounds)
        } else {
            program.admit(&hardware)
        };
        if let Err(e) = valid {
            return Err((e, program, hardware, tx, rx, copy));
        }
        Ok(Self {
            program,
            key,
            hardware,
            tx,
            rx,
            copy,
            ticket: None,
            started: false,
            uncertain: false,
            refusal: None,
            reply: None,
            complete: false,
            at: 0,
            part: 0,
            waiting: false,
            ring: 0,
            timer: None,
            clock_pair: None,
            domain: Trace::default(),
            topology: super::topology::Trace::default(),
            preemption: super::preemption::Trace::default(),
            identities: super::identity::Trace::default(),
            scheduling: super::schedule::Trace::default(),
            next_sequence: 1,
        })
    }
    /// Exact metadata used by the same enclosing Step's GPU Op.
    pub fn key(&self) -> Key {
        self.key
    }
    /// No timeout/retry clears uncertain device ownership.
    pub fn uncertain(&self) -> bool {
        self.uncertain
    }
    /// First actual mechanism failure and original operation; no retry/reset.
    pub fn refusal(&self) -> Option<Refusal> {
        self.refusal
    }
    /// Current original tape byte offset; observation only.
    pub fn offset(&self) -> usize {
        self.at
    }
    fn stable_clock(&mut self, high: u64, low: u64) -> Result<Option<u64>> {
        let a = self.hardware.read32(high)?;
        let b = self.hardware.read32(low)?;
        let c = self.hardware.read32(high)?;
        Ok((a == c).then_some((a as u64) << 32 | b as u64))
    }
    fn advance(&mut self) -> Result<bool> {
        let (k, a, v, p, next) = record(self.program.tape, self.at)?;
        if self.waiting {
            if self.hardware.read32(0xb830b0)? & 0x80000000 != 0 {
                return Ok(false);
            }
            self.waiting = false;
            self.at = next;
            return Ok(false);
        }
        let done = match k {
            0 => {
                self.complete = true;
                return Ok(true);
            }
            1 => {
                self.hardware.write32(a, v as u32)?;
                if a == 0xb830b0 && v & 0x80000000 != 0 {
                    self.waiting = true;
                    false
                } else {
                    true
                }
            }
            2 => self.hardware.read32(a)? == v as u32,
            3 | 13 | 23 => {
                let n = (p.len() - self.part).min(CHUNK);
                self.hardware.write(
                    if k == 3 {
                        Space::Ram
                    } else if k == 23 {
                        Space::Vram
                    } else {
                        Space::PhysicalBarOrRam
                    },
                    a + self.part as u64,
                    &p[self.part..self.part + n],
                )?;
                if k == 3 {
                    self.hardware.flush(a + self.part as u64, n as u64)?;
                }
                self.part += n;
                if self.part == p.len() {
                    if k == 3 && p.len() == gpu::gsp::RING_BYTES {
                        self.ring = a;
                    }
                    true
                } else {
                    false
                }
            }
            4 | 10 => {
                let bytes = if k == 10 {
                    self.tx[..p.len()].copy_from_slice(p);
                    p.len()
                } else {
                    Frame::encode(a as u8, p, self.tx)?.bytes().len()
                };
                let payload_len = w32(self.tx, 16) as usize;
                let payload = &mut self.tx[24..24 + payload_len];
                if a == 0x26 && payload_len == 2296 {
                    payload[520..528]
                        .copy_from_slice(&self.timer.ok_or(Error::Missing)?.to_le_bytes());
                }
                if a == 0x25
                    && payload_len == 272
                    && w32(payload, 12) == 0x4c
                    && w32(payload, 40) == 0x20801803
                {
                    payload[72..].fill(0);
                }
                let frame = Frame::parse(&self.tx[..bytes])?;
                match self.hardware.gsp_post(self.ring, frame) {
                    Err(Error::Busy) => return Ok(false),
                    other => other?,
                }
                if a == 0x25 {
                    self.domain.request(frame);
                    self.topology.request(frame)?;
                    self.preemption.request(frame);
                    self.identities.request(frame, &self.program.contexts);
                    self.scheduling.request(frame, &self.program.contexts);
                    if payload_len >= 32 {
                        self.next_sequence = self.next_sequence.max(
                            w32(frame.payload(), 24)
                                .checked_add(1)
                                .ok_or(Error::Bounds)?,
                        );
                    }
                }
                true
            }
            5 => {
                let Some(received) = self.hardware.gsp_receive(self.ring, self.rx)? else {
                    return Ok(false);
                };
                self.reply = Some(ReplyObservation {
                    kind: received.kind as u32,
                    bytes: received.bytes,
                    difference: p
                        .iter()
                        .zip(self.rx.iter().take(received.bytes))
                        .enumerate()
                        .find_map(|(index, (&expected, &actual))| {
                            (expected != actual).then_some((index, expected, actual))
                        }),
                });
                if received.kind as u64 != a
                    || received.bytes != p.len()
                    || self.rx[..received.bytes] != *p
                {
                    return Err(Error::Invalid);
                }
                self.domain.reply(&self.rx[..received.bytes]);
                self.topology.reply(&self.rx[..received.bytes])?;
                self.preemption.reply(&self.rx[..received.bytes]);
                self.identities.reply(&self.rx[..received.bytes]);
                self.scheduling.reply(&self.rx[..received.bytes]);
                self.reply = None;
                true
            }
            6 => {
                let Some(gpu) = self.stable_clock(0x118f58, 0x118f54)? else {
                    return Ok(false);
                };
                let realtime = match self.hardware.realtime_ns() {
                    Err(Error::Busy) => return Ok(false),
                    other => other?,
                };
                let offset = realtime.wrapping_sub(gpu);
                self.hardware.write32(0x118df8, (offset >> 32) as u32)?;
                self.hardware.write32(0x118df4, offset as u32 | 1)?;
                self.timer = Some(offset);
                true
            }
            7 => {
                if self.hardware.read32(a)? != v as u32 {
                    return Err(Error::Invalid);
                }
                true
            }
            11 => {
                self.hardware.pci_write(w64(p, 0), a, v, w64(p, 8))?;
                true
            }
            14 => {
                let pair = a & !7;
                let clock =
                    if let Some((old, clock)) = self.clock_pair.filter(|(old, _)| *old == pair) {
                        let _ = old;
                        clock
                    } else {
                        let Some(clock) = self.stable_clock(0xbb0084, 0xbb0080)? else {
                            return Ok(false);
                        };
                        self.clock_pair = Some((pair, clock));
                        clock
                    };
                let value = if v == 0xbb0080 {
                    clock as u32
                } else {
                    (clock >> 32) as u32
                };
                self.hardware
                    .write(Space::PhysicalBarOrRam, a, &value.to_le_bytes())?;
                true
            }
            16 => {
                let remaining = v - self.part as u64;
                let n = remaining.min(CHUNK as u64);
                self.hardware.flush(a + self.part as u64, n)?;
                self.part += n as usize;
                if self.part as u64 == v {
                    self.hardware.read32(0)?;
                    true
                } else {
                    false
                }
            }
            17 => {
                self.hardware.read32(a)?;
                true
            }
            18 => {
                self.hardware.write(Space::Bar, a, p)?;
                true
            }
            19 => {
                self.hardware
                    .read(Space::Bar, a, &mut self.copy[..v as usize])?;
                true
            }
            20 => {
                if self.hardware.read32(0xb8300c)? != w32(p, 20) {
                    return Err(Error::Invalid);
                }
                true
            }
            24 => {
                let (src, bytes, source, dest) = (w64(p, 0), w64(p, 8), w64(p, 16), w64(p, 24));
                let n = (bytes - self.part as u64).min(CHUNK as u64) as usize;
                let backwards = source == dest && a > src && a < src + bytes;
                let offset = if backwards {
                    bytes - self.part as u64 - n as u64
                } else {
                    self.part as u64
                };
                self.hardware.read(
                    if source == 1 { Space::Vram } else { Space::Ram },
                    src + offset,
                    &mut self.copy[..n],
                )?;
                self.hardware.write(
                    if dest == 1 { Space::Vram } else { Space::Ram },
                    a + offset,
                    &self.copy[..n],
                )?;
                if dest == 0 {
                    self.hardware.flush(a + offset, n as u64)?;
                }
                self.part += n;
                self.part as u64 == bytes
            }
            27 | 29 | 30 | 31 | 33 => true,
            28 => {
                let actual = self.domain.finish(self.program.root)?;
                if actual != self.program.domain {
                    return Err(Error::Invalid);
                }
                true
            }
            _ => return Err(Error::Unsupported),
        };
        if done {
            self.at = next;
            self.part = 0;
        }
        Ok(false)
    }
    /// Extract the SAME resource owner only after this exact nonempty bootstrap
    /// Op and whole empty-batch activation Step completed, not an empty Step.
    /// Bootstrap completion is not code/weights/KV initialization or model Ready.
    pub fn finish<const N: usize, const B: usize>(
        self,
        step: &Step<'_, N, B>,
        index: usize,
        device: usize,
    ) -> core::result::Result<Booted<'a, H>, Self> {
        let same_node=u16::try_from(index).ok().and_then(|index|step.drained_node(index).ok()).is_some_and(|node|{
            node.device==device && matches!(node.op,Op::Gpu{program,segment,bindings} if self.key==Key{program,segment,bindings})
        });
        let same_ticket = u16::try_from(index).ok().is_some_and(|op| {
            self.ticket
                == Some(Ticket {
                    step: step.id(),
                    op,
                })
        });
        let valid = self.complete
            && !self.uncertain
            && step.status() == Status::Complete
            && step.batch().is_empty()
            && same_ticket
            && same_node;
        if !valid {
            return Err(self);
        }
        Ok(Booted {
            hardware: self.hardware,
            program: self.program,
            tx: self.tx,
            rx: self.rx,
            copy: self.copy,
            ring: self.ring,
            next_sequence: self.next_sequence,
            compute: self.topology.compute(),
            preemption: self.preemption,
            identities: self.identities,
            scheduling: self.scheduling,
            posting: None,
        })
    }
    /// Recover original resources only after actual firmware/GPU DMA quiescence.
    /// # Safety
    /// The physical reset owner has ACTUALLY stopped every GPU/GSP reader/writer;
    /// no timeout, parse success, failed Step or TX cursor can prove that fact.
    pub unsafe fn after_reset(self) -> (H, &'a mut [u8], &'a mut [u8], &'a mut [u8]) {
        (self.hardware, self.tx, self.rx, self.copy)
    }
}
fn engine(_: Error) -> crate::Error {
    crate::Error::Engine
}
impl<H: Hardware> Device for Executor<'_, H> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, batch: &[Work]) -> crate::Result<Posted> {
        if self.started || self.uncertain {
            return Ok(Posted::Busy);
        }
        if ticket.step == 0
            || !batch.is_empty()
            || !matches!(*op,Op::Gpu{program,segment,bindings}if self.key==Key{program,segment,bindings})
        {
            return Err(crate::Error::Invalid);
        }
        self.ticket = Some(ticket);
        self.started = true;
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> crate::Result<Option<Completion>> {
        if self.uncertain {
            return Err(crate::Error::Invalid);
        }
        if !self.started || self.complete {
            return Ok(None);
        }
        match self.advance() {
            Ok(true) => Ok(Some(Completion {
                ticket: self.ticket.unwrap(),
                result: Ok(()),
                busy_ns: 0,
            })),
            Ok(false) => Ok(None),
            Err(e) => {
                let (kind, address, value, payload_bytes) = record(self.program.tape, self.at)
                    .map(|(kind, address, value, payload, _)| (kind, address, value, payload.len()))
                    .unwrap_or((u32::MAX, 0, 0, 0));
                self.refusal = Some(Refusal {
                    error: e,
                    offset: self.at,
                    part: self.part,
                    kind,
                    address,
                    value,
                    payload_bytes,
                    reply: self.reply,
                });
                self.uncertain = true;
                Err(engine(e))
            }
        }
    }
}
/// Completed original bootstrap, retaining all actual hardware and scratch.
/// It gives no model Ready or Version grant and does not release the GSP ring.
pub struct Booted<'a, H: Hardware> {
    preemption: super::preemption::Trace,
    identities: super::identity::Trace,
    scheduling: super::schedule::Trace,
    posting: Option<super::posting::Posting>,
    compute: Option<super::topology::Compute>,
    hardware: H,
    program: Program<'a>,
    tx: &'a mut [u8],
    rx: &'a mut [u8],
    copy: &'a mut [u8],
    ring: u64,
    next_sequence: u32,
}
impl<'a, H: Hardware> Booted<'a, H> {
    /// Exact geometry from the already acknowledged static-GR control, if present.
    pub fn compute(&self) -> Result<super::topology::Compute> {
        self.compute.ok_or(Error::Missing)
    }

    /// The original channel order/roles and live acknowledged compute modes.
    /// An absent mode stays fence-only; no RPC is issued by reading this table.
    /// ModelOS's own schedule replaces the order's levels once all its
    /// replies are in (`replace_schedule`).
    pub fn runlists(&self) -> crate::gpu::runlist::Runlists {
        let order = crate::gpu::runlist::Runlists::of(
            (0..self.program.contexts.len())
                .filter_map(|at| self.program.contexts.get(at).ok().map(|c| c.role())),
        );
        self.levels().unwrap_or(order).with_preemption(|at| {
            self.program
                .contexts
                .get(at)
                .ok()
                .and_then(|c| self.preemption.mode(c.channel()))
        })
    }

    /// Same native context's actual accepted allocation and live success reply.
    /// This observes identity/flags, not model initialization or a clear fence.
    pub fn channel_allocation(&self, index: usize) -> Option<super::identity::Allocation> {
        self.identities.get(index)
    }
    /// Original RM channel/TSG/subdevice allocations with collected live
    /// success replies, in this bootstrap's actual channel namespace.
    pub fn schedule_handles(&self) -> super::schedule::Handles {
        self.scheduling.handles()
    }

    /// Live acknowledged private domain that matched the original expectation.
    pub fn domain(&self) -> Domain {
        self.program.domain
    }
    /// Original placement, checked by the retained hardware's actual capacity.
    pub fn owner(&self) -> Owner {
        self.program.owner
    }
    /// Same tape's actual native contexts, for subsequent exact resource handoff.
    pub fn contexts(&self) -> &Contexts<'a> {
        &self.program.contexts
    }
    /// The next sequence after actually posted original RPCs, for this GSP owner.
    pub fn next_sequence(&self) -> u32 {
        self.next_sequence
    }
    /// Disable device preemption by requesting WFI in the original RM controls.
    /// Once accepted, the retained initial schedule ignores later policy edits.
    /// runlists() continues reporting only actually acknowledged modes.
    pub fn post_initial_schedule(&mut self, preemption: bool) -> Result<bool> {
        let mut lists = self.runlists();
        if !preemption {
            lists = lists.with_preemption(|_| Some(crate::gpu::runlist::Preemption::Fence));
        }
        self.post_schedule(&lists)
    }
    /// Advance the initial schedule on the SAME live GSP queue. The first call
    /// freezes all controls using acknowledged allocation handles; later calls
    /// retain that plan through Busy, accepted posts and actual replies. Each
    /// call performs at most one post or receive. Completion is idempotent.
    pub fn post_schedule(&mut self, lists: &crate::gpu::runlist::Runlists) -> Result<bool> {
        if self.ring == 0 {
            return Err(Error::Missing);
        }
        if self.posting.is_none() {
            self.posting = Some(self.prepare_schedule(lists)?);
        }
        let result = self.poll_schedule();
        if let Err(error) = result {
            self.posting.as_mut().unwrap().failed = Some(error);
        }
        result
    }
    fn prepare_schedule(
        &self,
        lists: &crate::gpu::runlist::Runlists,
    ) -> Result<super::posting::Posting> {
        let handles = self.schedule_handles();
        super::posting::Posting::prepare(
            lists,
            handles.client().ok_or(Error::Missing)?,
            |at| handles.channel(at),
            |at| handles.group(at),
            handles.subdevice().ok_or(Error::Missing)?,
            self.next_sequence,
        )
    }
    /// ModelOS's own schedule (`engine::owner_loop::schedule_plan`) replaces
    /// one whose controls all have their replies: the same
    /// `Runlists::controls` encoding, posted by `post_schedule` on the same
    /// queue at the next sequence. A plan equal to the held one posts
    /// nothing; a schedule still in flight finishes first, and a refused one
    /// stays refused. `schedule_ready` stays true throughout, since the GSP
    /// handoff happened with the first schedule.
    pub fn replace_schedule(&mut self, lists: &crate::gpu::runlist::Runlists) -> Result<bool> {
        if self.ring == 0 {
            return Err(Error::Missing);
        }
        let posting = self.posting.as_ref().ok_or(Error::Missing)?;
        if posting.complete() && posting.plan != *lists {
            let held = self.levels().unwrap_or(posting.plan);
            let mut next = self.prepare_schedule(lists)?;
            next.settled = Some(held);
            self.posting = Some(next);
        }
        self.post_schedule(lists)
    }
    /// The levels of ModelOS's own schedule: the replacement once all its
    /// replies are in, else the schedule it replaces. None before one.
    fn levels(&self) -> Option<crate::gpu::runlist::Runlists> {
        let posting = self.posting.as_ref()?;
        let held = posting.settled?;
        Some(if posting.complete() {
            posting.plan
        } else {
            held
        })
    }
    fn poll_schedule(&mut self) -> Result<bool> {
        let posting = self.posting.as_mut().ok_or(Error::Missing)?;
        if let Some(error) = posting.failed {
            return Err(error);
        }
        if posting.complete() {
            return Ok(true);
        }
        if posting.waiting {
            let Some(received) = self.hardware.gsp_receive(self.ring, self.rx)? else {
                return Ok(false);
            };
            let payload = self.rx.get(..received.bytes).ok_or(Error::Bounds)?;
            if posting.reply(received, payload)? {
                self.preemption.reply(payload);
            }
            return Ok(posting.complete());
        }
        let frame = Frame::encode(0x25, posting.payload(), self.tx)?;
        match self.hardware.gsp_post(self.ring, frame) {
            Err(Error::Busy) => return Ok(false),
            other => other?,
        }
        self.preemption.request(frame);
        self.next_sequence += 1; // prepare checked the entire range before publication.
        posting.waiting = true;
        Ok(false)
    }
    /// All initial controls have their actual successful replies collected.
    /// This is GSP handoff readiness, not a model initialization grant.
    pub fn schedule_ready(&self) -> bool {
        self.posting
            .as_ref()
            .is_some_and(|p| p.complete() || p.settled.is_some())
    }
    /// Borrow the SAME fenced hardware for a serialized resource handoff.
    /// This does not release original GSP/RAM/BAR owners or grant model Ready.
    pub(crate) fn hardware_mut(&mut self) -> &mut H {
        &mut self.hardware
    }
    /// Transfer all original owners for subsequent channel/Image activation.
    /// A concrete Hardware owner still enforces its own reset/drain obligations.
    pub fn into_parts(self) -> (H, &'a mut [u8], &'a mut [u8], &'a mut [u8]) {
        (self.hardware, self.tx, self.rx, self.copy)
    }
}

#[cfg(test)]
#[path = "execution_schedule_tests.rs"]
mod schedule_tests;
impl<'a> Booted<'a, super::ports::Mapped<'a>> {
    /// Keep the same BAR/GSP/RAM ownership and single invalidation sequence.
    /// Repeated/uncertain/busy handoff refuses without granting another owner.
    pub fn take_mmu(
        &mut self,
    ) -> Result<
        crate::gpu::page_tables::mmu::Mmu<'a, super::ports::ArenaRam<'a>, super::ports::Shared<'a>>,
    > {
        self.hardware_mut().take_mmu()
    }
}
