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
    Post(u8),
    Poll(u8),
    Ready,
    Held(Error),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Pending,
    Ready,
}
pub struct Controller<'a, R: ControllerRegisters> {
    registers: R,
    admin: Queue<'a>,
    io: Queue<'a>,
    identify: MemoryRegion<CoherentRam>,
    namespace_id: u32,
    stage: Stage,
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
        identify: MemoryRegion<CoherentRam>,
        namespace_id: u32,
    ) -> Self {
        Self {
            registers,
            admin,
            io,
            identify,
            namespace_id,
            stage: Stage::Disable,
            page_shift: 12,
            max_bytes: u32::MAX,
            namespace: None,
        }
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
            Stage::Post(command) => ["ControllerPost", "NamespacePost", "CqPost", "SqPost"][command as usize],
            Stage::Poll(command) => ["ControllerPoll", "NamespacePoll", "CqPoll", "SqPoll"][command as usize],
            Stage::Ready => "Ready",
            Stage::Held(_) => "Held",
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
    fn write64(&mut self, offset: u64, value: u64) -> Result<()> {
        self.registers.write32(offset, value as u32)?;
        Ok(self.registers.write32(offset + 4, (value >> 32) as u32)?)
    }
    fn byte(&self, offset: usize) -> u8 {
        unsafe { ptr::read_volatile(self.identify.pointer().add(offset)) }
    }
    /// Each call advances a bounded owner action and returns promptly. Caller
    /// deadlines/cancellation are policy; they never manufacture a DMA fence.
    pub fn poll(&mut self) -> Result<Progress> {
        let result = self.advance();
        if let Err(error) = result {
            self.stage = Stage::Held(error);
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
                let cap =
                    self.registers.read32(0)? as u64 | ((self.registers.read32(4)? as u64) << 32);
                if cap & (1 << 37) == 0 {
                    return Err(Error::Invalid);
                }
                let limit = (cap & 65535) + 1;
                self.page_shift = 12 + ((cap >> 48) & 15) as u8;
                if self.admin.depth() as u64 > limit
                    || self.io.depth() as u64 > limit
                    || self.page_shift > 12 + ((cap >> 52) & 15) as u8
                {
                    return Err(Error::Invalid);
                }
                self.registers
                    .write32(0x24, (self.admin.depth() as u32 - 1) * 0x10001)?;
                self.write64(0x28, self.admin.sq.address())?;
                self.write64(0x30, self.admin.cq.address())?;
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
                    self.stage = Stage::Post(0);
                }
            }
            Stage::Post(index) => {
                let command = match index {
                    0 | 1 => Command {
                        opcode: 6,
                        namespace: if index == 0 { 0 } else { self.namespace_id },
                        prp1: self.identify.address(),
                        words: [u32::from(index == 0), 0, 0, 0, 0, 0],
                        ..Command::default()
                    },
                    _ => Command {
                        opcode: if index == 2 { 5 } else { 1 },
                        prp1: if index == 2 { self.io.cq.address() } else { self.io.sq.address() },
                        words: [
                            self.io.qid as u32 | ((self.io.depth() as u32 - 1) << 16),
                            1 | if index == 2 { 0 } else { (self.io.qid as u32) << 16 },
                            0, 0, 0, 0,
                        ],
                        ..Command::default()
                    },
                };
                if self.admin.submit(&mut self.registers, index as u64, |_| Ok(command))? == Submitted::Accepted {
                    self.stage = Stage::Poll(index);
                }
            }
            Stage::Poll(index) => {
                let Some(done) = self.admin.poll(&mut self.registers)? else {
                    return Ok(Progress::Pending);
                };
                if !done.succeeded() {
                    return Err(Error::Io(done.status));
                }
                if index == 0 {
                    let shift = self.byte(77);
                    self.max_bytes = if shift == 0 {
                        u32::MAX
                    } else {
                        1u32.checked_shl(self.page_shift as u32 + shift as u32).unwrap_or(u32::MAX)
                    };
                } else if index == 1 {
                    let blocks = core::array::from_fn(|i| self.byte(i));
                    let format = self.byte(26) & 15;
                    if self.byte(26) & 0xf0 != 0 || format > self.byte(25) || self.byte(29) != 0 {
                        return Err(Error::Invalid);
                    }
                    let offset = 128 + format as usize * 4;
                    if self.byte(offset) != 0 || self.byte(offset + 1) != 0 {
                        return Err(Error::Invalid);
                    }
                    self.namespace = Some(Namespace::new(
                        self.namespace_id,
                        u64::from_le_bytes(blocks),
                        self.byte(offset + 2),
                        self.max_bytes,
                    )?);
                } else if index == 3 {
                    self.stage = Stage::Ready;
                    return Ok(Progress::Ready);
                }
                self.stage = Stage::Post(index + 1);
            }
            Stage::Ready => return Ok(Progress::Ready),
            Stage::Held(error) => return Err(error),
        }
        Ok(Progress::Pending)
    }
}

#[cfg(test)]
mod tests;
