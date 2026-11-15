// SPDX-License-Identifier: MIT
//! Asynchronous controller takeover, Identify and queue creation. One owner
//! retains admin/I/O/DMA resources; no spin waits or reset-time implicit frees.
use super::*;
/// Platform owns the PCI function and supplies an actual DMA-drain proof.
/// Clearing RDY alone is not authority to recycle device-visible Object bytes.
pub trait ControllerRegisters: Registers {
    fn bus_master(&mut self, enabled: bool) -> Result<()>;
    fn dma_stopped(&mut self) -> Result<bool>;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Disable,
    WaitDisabled,
    BusOff,
    DrainOld,
    Configure,
    WaitReady,
    ControllerPost,
    ControllerPoll,
    NamespacePost,
    NamespacePoll,
    CqPost,
    CqPoll,
    SqPost,
    SqPoll,
    Ready,
    StopDisable,
    StopWait,
    StopBusOff,
    StopDrain,
    Stopped,
    Held,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Pending,
    Ready,
    Stopped,
}
pub struct Controller<'a, R: ControllerRegisters> {
    registers: R,
    admin: Queue<'a>,
    io: Queue<'a>,
    identify: DmaRegion<u8>,
    namespace_id: u32,
    access: Access,
    stage: Stage,
    error: Option<Error>,
    next: u64,
    expected: u64,
    cap: u64,
    page_shift: u8,
    max_bytes: u32,
    namespace: Option<Namespace>,
}
impl<'a, R: ControllerRegisters> Controller<'a, R> {
    /// # Safety
    /// Exclusive PCI owner and mutually disjoint charged admin/I/O/Identify
    /// DMA Objects. They remain owned through READY and all accepted work;
    /// only a completed stop plus the platform DMA-drain proof allows release.
    pub unsafe fn bind(
        registers: R,
        admin: Queue<'a>,
        io: Queue<'a>,
        identify: DmaRegion<u8>,
        namespace_id: u32,
        access: Access,
    ) -> Result<Self> {
        if admin.qid != 0
            || io.qid == 0
            || admin.active() != 0
            || io.active() != 0
            || !identify.valid()
            || identify.entries < 4096
            || identify.bus & 4095 != 0
            || namespace_id == 0
            || namespace_id == u32::MAX
        {
            return Err(Error::Invalid);
        }
        let dma = [
            (admin.sq.bus, admin.sq.entries as u64 * 64),
            (admin.cq.bus, admin.cq.entries as u64 * 16),
            (io.sq.bus, io.sq.entries as u64 * 64),
            (io.cq.bus, io.cq.entries as u64 * 16),
            (identify.bus, identify.entries as u64),
        ];
        for i in 0..dma.len() {
            for j in 0..i {
                if dma[i].0 < dma[j].0 + dma[j].1 && dma[j].0 < dma[i].0 + dma[i].1 {
                    return Err(Error::Invalid);
                }
            }
        }
        let cpu = [
            (admin.sq.cpu as usize, admin.sq.entries * 64),
            (admin.cq.cpu as usize, admin.cq.entries * 16),
            (
                admin.slots.as_ptr() as usize,
                core::mem::size_of_val(admin.slots),
            ),
            (io.sq.cpu as usize, io.sq.entries * 64),
            (io.cq.cpu as usize, io.cq.entries * 16),
            (io.slots.as_ptr() as usize, core::mem::size_of_val(io.slots)),
            (identify.cpu as usize, identify.entries),
        ];
        for i in 0..cpu.len() {
            for j in 0..i {
                if cpu[i].0 < cpu[j].0 + cpu[j].1 && cpu[j].0 < cpu[i].0 + cpu[i].1 {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(Self {
            registers,
            admin,
            io,
            identify,
            namespace_id,
            access,
            stage: Stage::Disable,
            error: None,
            next: 1,
            expected: 0,
            cap: 0,
            page_shift: 12,
            max_bytes: u32::MAX,
            namespace: None,
        })
    }
    /// Current owner phase for a retained boot-failure diagnostic. This does
    /// not poll hardware, acknowledge work or grant permission to retire DMA.
    pub fn phase(&self) -> &'static str {
        match self.stage {
            Stage::Disable => "Disable",
            Stage::WaitDisabled => "WaitDisabled",
            Stage::BusOff => "BusOff",
            Stage::DrainOld => "DrainOld",
            Stage::Configure => "Configure",
            Stage::WaitReady => "WaitReady",
            Stage::ControllerPost => "ControllerPost",
            Stage::ControllerPoll => "ControllerPoll",
            Stage::NamespacePost => "NamespacePost",
            Stage::NamespacePoll => "NamespacePoll",
            Stage::CqPost => "CqPost",
            Stage::CqPoll => "CqPoll",
            Stage::SqPost => "SqPost",
            Stage::SqPoll => "SqPoll",
            Stage::Ready => "Ready",
            Stage::StopDisable => "StopDisable",
            Stage::StopWait => "StopWait",
            Stage::StopBusOff => "StopBusOff",
            Stage::StopDrain => "StopDrain",
            Stage::Stopped => "Stopped",
            Stage::Held => "Held",
        }
    }
    pub fn namespace(&self) -> Option<Namespace> {
        if self.stage == Stage::Ready {
            self.namespace
        } else {
            None
        }
    }
    pub fn page_bytes(&self) -> u64 {
        1u64 << self.page_shift
    }
    pub fn capabilities(&self) -> u64 {
        self.cap
    }
    /// The block adapter borrows the same owner; admin and Identify leases are
    /// retained, rather than leaving an enabled controller with dangling queues.
    pub fn io(&mut self) -> Result<(&mut Queue<'a>, &mut R)> {
        if self.stage != Stage::Ready {
            return Err(Error::Uncertain);
        }
        Ok((&mut self.io, &mut self.registers))
    }
    pub fn io_depth(&self) -> usize {
        self.io.depth()
    }
    pub fn active(&self) -> usize {
        self.io.active()
    }
    pub fn uncertain(&self) -> bool {
        self.stage == Stage::Held || self.io.uncertain() || self.admin.uncertain()
    }
    fn write64(&mut self, offset: u64, value: u64) -> Result<()> {
        self.registers.write32(offset, value as u32)?;
        self.registers.write32(offset + 4, (value >> 32) as u32)
    }
    fn post_admin(&mut self, command: Command, poll: Stage) -> Result<Progress> {
        let next = self.next.checked_add(1).ok_or(Error::Capacity)?;
        match self
            .admin
            .submit(&mut self.registers, self.next, |_| Ok(command))?
        {
            Submitted::Busy => Ok(Progress::Pending),
            Submitted::Accepted => {
                self.expected = self.next;
                self.next = next;
                self.stage = poll;
                Ok(Progress::Pending)
            }
        }
    }
    fn admin_done(&mut self) -> Result<bool> {
        match self.admin.poll(&mut self.registers)? {
            None => Ok(false),
            Some(done) => {
                if done.cookie != self.expected {
                    return Err(Error::Uncertain);
                }
                if !done.succeeded() {
                    return Err(Error::Io(done.status));
                }
                Ok(true)
            }
        }
    }
    fn byte(&self, offset: usize) -> u8 {
        unsafe { ptr::read_volatile(self.identify.cpu.add(offset)) }
    }
    fn namespace_data(&self) -> Result<Namespace> {
        let mut blocks = [0u8; 8];
        for (i, byte) in blocks.iter_mut().enumerate() {
            *byte = self.byte(i);
        }
        let format = self.byte(26) & 15;
        if self.byte(26) & 0xf0 != 0
            || format > self.byte(25)
            || self.byte(29) != 0
            || (self.access == Access::ExclusiveCache && self.byte(99) & 1 != 0)
        {
            return Err(Error::Invalid);
        }
        let offset = 128 + format as usize * 4;
        if self.byte(offset) != 0 || self.byte(offset + 1) != 0 {
            return Err(Error::Invalid);
        }
        Namespace::new(
            self.namespace_id,
            u64::from_le_bytes(blocks),
            self.byte(offset + 2),
            self.max_bytes,
            self.access,
        )
    }
    /// Each call advances a bounded owner action and returns promptly. Caller
    /// deadlines/cancellation are policy; they never manufacture a DMA fence.
    pub fn poll(&mut self) -> Result<Progress> {
        if self.stage == Stage::Held {
            return Err(self.error.unwrap_or(Error::Uncertain));
        }
        let result = self.advance();
        if let Err(error) = result {
            self.error = Some(error);
            self.stage = Stage::Held;
        }
        result
    }
    fn advance(&mut self) -> Result<Progress> {
        match self.stage {
            Stage::Disable => {
                self.registers.write32(0x14, 0)?;
                self.stage = Stage::WaitDisabled;
            }
            Stage::WaitDisabled => {
                if self.registers.read32(0x1c)? & 1 == 0 {
                    self.stage = Stage::BusOff;
                }
            }
            Stage::BusOff => {
                self.registers.bus_master(false)?;
                self.stage = Stage::DrainOld;
            }
            Stage::DrainOld => {
                if self.registers.dma_stopped()? {
                    self.stage = Stage::Configure;
                }
            }
            Stage::Configure => {
                self.cap =
                    self.registers.read32(0)? as u64 | ((self.registers.read32(4)? as u64) << 32);
                if self.cap & (1 << 37) == 0 {
                    return Err(Error::Invalid);
                }
                let limit = (self.cap & 65535) + 1;
                self.page_shift = 12 + ((self.cap >> 48) & 15) as u8;
                let page = self.page_bytes();
                let stride = 4u32 << ((self.cap >> 32) & 15);
                if self.admin.depth() > 4096
                    || self.admin.depth() as u64 > limit
                    || self.io.depth() as u64 > limit
                    || self.page_shift > 12 + ((self.cap >> 52) & 15) as u8
                    || self.identify.bus & (page - 1) != 0
                    || self.admin.sq.bus & (page - 1) != 0
                    || self.admin.cq.bus & (page - 1) != 0
                    || self.io.sq.bus & (page - 1) != 0
                    || self.io.cq.bus & (page - 1) != 0
                    || self.admin.sq_doorbell != 0x1000
                    || self.admin.cq_doorbell != 0x1000 + stride as u64
                    || self.io.sq_doorbell != 0x1000 + self.io.qid as u64 * 2 * stride as u64
                    || self.io.cq_doorbell != self.io.sq_doorbell + stride as u64
                {
                    return Err(Error::Invalid);
                }
                self.registers
                    .write32(0x24, (self.admin.depth() as u32 - 1) * 0x10001)?;
                self.write64(0x28, self.admin.submission_bus())?;
                self.write64(0x30, self.admin.completion_bus())?;
                self.registers.bus_master(true)?;
                self.registers.write32(
                    0x14,
                    1 | ((self.page_shift as u32 - 12) << 7) | (6 << 16) | (4 << 20),
                )?;
                self.stage = Stage::WaitReady;
            }
            Stage::WaitReady => {
                let status = self.registers.read32(0x1c)?;
                if status & 2 != 0 {
                    return Err(Error::Uncertain);
                }
                if status & 1 != 0 {
                    self.stage = Stage::ControllerPost;
                }
            }
            Stage::ControllerPost => {
                return self.post_admin(
                    Command {
                        opcode: 6,
                        prp1: self.identify.bus,
                        words: [1, 0, 0, 0, 0, 0],
                        ..Command::default()
                    },
                    Stage::ControllerPoll,
                )
            }
            Stage::ControllerPoll => {
                if self.admin_done()? {
                    let shift = self.byte(77);
                    self.max_bytes = if shift == 0 {
                        u32::MAX
                    } else {
                        let power = self.page_shift as u32 + shift as u32;
                        if power >= 32 {
                            u32::MAX
                        } else {
                            1u32 << power
                        }
                    };
                    self.stage = Stage::NamespacePost;
                }
            }
            Stage::NamespacePost => {
                return self.post_admin(
                    Command {
                        opcode: 6,
                        namespace: self.namespace_id,
                        prp1: self.identify.bus,
                        ..Command::default()
                    },
                    Stage::NamespacePoll,
                )
            }
            Stage::NamespacePoll => {
                if self.admin_done()? {
                    self.namespace = Some(self.namespace_data()?);
                    self.stage = Stage::CqPost;
                }
            }
            Stage::CqPost => {
                return self.post_admin(
                    Command {
                        opcode: 5,
                        prp1: self.io.completion_bus(),
                        words: [
                            self.io.qid as u32 | ((self.io.depth() as u32 - 1) << 16),
                            1,
                            0,
                            0,
                            0,
                            0,
                        ],
                        ..Command::default()
                    },
                    Stage::CqPoll,
                )
            }
            Stage::CqPoll => {
                if self.admin_done()? {
                    self.stage = Stage::SqPost;
                }
            }
            Stage::SqPost => {
                return self.post_admin(
                    Command {
                        opcode: 1,
                        prp1: self.io.submission_bus(),
                        words: [
                            self.io.qid as u32 | ((self.io.depth() as u32 - 1) << 16),
                            1 | ((self.io.qid as u32) << 16),
                            0,
                            0,
                            0,
                            0,
                        ],
                        ..Command::default()
                    },
                    Stage::SqPoll,
                )
            }
            Stage::SqPoll => {
                if self.admin_done()? {
                    self.stage = Stage::Ready;
                    return Ok(Progress::Ready);
                }
            }
            Stage::Ready => return Ok(Progress::Ready),
            Stage::StopDisable => {
                self.registers.write32(0x14, 0)?;
                self.stage = Stage::StopWait;
            }
            Stage::StopWait => {
                if self.registers.read32(0x1c)? & 1 == 0 {
                    self.stage = Stage::StopBusOff;
                }
            }
            Stage::StopBusOff => {
                self.registers.bus_master(false)?;
                self.stage = Stage::StopDrain;
            }
            Stage::StopDrain => {
                if self.registers.dma_stopped()? {
                    self.stage = Stage::Stopped;
                    return Ok(Progress::Stopped);
                }
            }
            Stage::Stopped => return Ok(Progress::Stopped),
            Stage::Held => return Err(Error::Uncertain),
        }
        Ok(Progress::Pending)
    }
    /// Stop is also recovery from unknown commands. Their data remains held;
    /// no completion is fabricated and no ObjectMove may commit from this.
    pub fn stop(&mut self) -> Result<Progress> {
        if !matches!(
            self.stage,
            Stage::StopDisable
                | Stage::StopWait
                | Stage::StopBusOff
                | Stage::StopDrain
                | Stage::Stopped
        ) {
            self.stage = Stage::StopDisable;
        }
        self.poll()
    }
    /// Only this successful platform drain releases the device resource borrow.
    pub fn release(self) -> core::result::Result<(R, Queue<'a>, Queue<'a>, DmaRegion<u8>), Self> {
        if self.stage != Stage::Stopped {
            return Err(self);
        }
        Ok((self.registers, self.admin, self.io, self.identify))
    }
}

#[cfg(test)]
#[path = "nvme_controller_tests.rs"]
mod tests;
