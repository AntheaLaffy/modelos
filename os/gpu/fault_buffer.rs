// SPDX-License-Identifier: MIT
//! Blackwell replayable C369 ring1 on the real VF MMU register interface.
//! The MMIO owner is borrowed per action so one GPU owner serializes this with
//! its existing MMU; no second BAR alias, allocation or IRQ owner is introduced.
use super::{
    fault::{self, Fault},
    notification::DmaRing,
};
use crate::resources::{Error, Result};
const LO: u64 = 0xb83020;
const HI: u64 = 0xb83024;
const GET: u64 = 0xb83028;
const PUT: u64 = 0xb8302c;
const SIZE: u64 = 0xb83030;
const ENABLE: u32 = 1 << 31;
const INDEX: u32 = 0xfffff;
pub trait Registers {
    fn read32(&mut self, offset: u64) -> Result<u32>;
    fn write32(&mut self, offset: u64, value: u32) -> Result<()>;
    /// Actual fault producer stopped and preceding DMA writes drained. A work
    /// fence is not this proof, and faulted work is not assumed complete.
    fn fault_dma_stopped(&mut self) -> Result<bool>;
    fn publish_dma(&mut self) -> Result<()>;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Disable,
    Drain,
    Configure,
    Live,
    StopDisable,
    StopDrain,
    Stopped,
    Held,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Pending,
    Live,
    Stopped,
}
pub struct FaultBuffer<'a> {
    ring: DmaRing<'a>,
    physical: u64,
    stage: Stage,
}
impl<'a> FaultBuffer<'a> {
    /// # Safety
    /// Exclusive inherited ring1 engine/notification ownership, charged coherent
    /// SYS_COH physical DMA backing and all original channel/context leases.
    /// Caller retains every resource through explicit disable and actual drain,
    /// including faults, timeouts and partial register programming failures.
    pub unsafe fn bind(
        words: &'a mut [[u32; 8]],
        physical: u64,
    ) -> core::result::Result<Self, (Error, &'a mut [[u32; 8]])> {
        if words.is_empty()
            || words.len() > INDEX as usize
            || physical == 0
            || physical & 4095 != 0
            || physical
                .checked_add(words.len() as u64 * 32)
                .is_none_or(|end| end > 1 << 52)
        {
            return Err((Error::Invalid, words));
        }
        let ring = DmaRing::bind(words, 0)?;
        Ok(Self {
            ring,
            physical,
            stage: Stage::Disable,
        })
    }
    pub fn uncertain(&self) -> bool {
        self.stage == Stage::Held || self.ring.uncertain()
    }
    pub fn retained_fault(&self) -> Option<Fault> {
        self.ring.pending().map(fault::decode)
    }
    fn hold(&mut self) -> Error {
        self.stage = Stage::Held;
        Error::Uncertain
    }
    fn disable(&mut self, io: &mut impl Registers) -> Result<()> {
        let size = io.read32(SIZE)?;
        io.write32(SIZE, size & !ENABLE)?;
        if io.read32(SIZE)? & ENABLE != 0 {
            return Err(Error::Uncertain);
        }
        Ok(())
    }
    /// Bounded initialization/stop actions, with no host spin or sleep.
    pub fn progress(&mut self, io: &mut impl Registers) -> Result<Progress> {
        let result = self.advance(io);
        if result.is_err() {
            self.hold();
        }
        result
    }
    fn advance(&mut self, io: &mut impl Registers) -> Result<Progress> {
        match self.stage {
            Stage::Disable => {
                self.disable(io)?;
                self.stage = Stage::Drain;
            }
            Stage::Drain => {
                if io.fault_dma_stopped()? {
                    self.stage = Stage::Configure;
                }
            }
            Stage::Configure => {
                let get = io.read32(PUT)? & INDEX;
                if get as usize >= self.ring.entries() {
                    return Err(Error::Invalid);
                }
                unsafe {
                    self.ring.reset(get as usize)?;
                }
                io.publish_dma()?;
                io.write32(HI, (self.physical >> 32) as u32)?;
                io.write32(LO, self.physical as u32 | 5)?; // SYS_COH physical
                io.write32(GET, get)?;
                io.write32(GET, get | 0xc0000000)?;
                let size = self.ring.entries() as u32 | ENABLE;
                io.write32(SIZE, size)?;
                if io.read32(SIZE)? != size {
                    return Err(Error::Uncertain);
                }
                self.stage = Stage::Live;
                return Ok(Progress::Live);
            }
            Stage::Live => return Ok(Progress::Live),
            Stage::Held => return Err(Error::Uncertain),
            Stage::StopDisable => {
                self.disable(io)?;
                self.stage = Stage::StopDrain;
            }
            Stage::StopDrain => {
                if io.fault_dma_stopped()? {
                    self.stage = Stage::Stopped;
                    return Ok(Progress::Stopped);
                }
            }
            Stage::Stopped => return Ok(Progress::Stopped),
        }
        Ok(Progress::Pending)
    }
    /// Publish an entry to the owner only after its actual GET acknowledgement.
    /// This acknowledgement alone is not mapping completion or a replay grant.
    pub fn poll(&mut self, io: &mut impl Registers) -> Result<Option<Fault>> {
        if self.uncertain() {
            return Err(Error::Uncertain);
        }
        if self.stage != Stage::Live {
            return Err(Error::Busy);
        }
        let result = (|| {
            let put = io.read32(PUT)?;
            let Some(words) = self.ring.peek(put, INDEX, 0xc0000000)? else {
                return Ok(None);
            };
            let event = fault::decode(words);
            self.ring.acknowledge(|get| {
                io.write32(GET, get)?;
                if io.read32(GET)? & INDEX != get {
                    return Err(Error::Uncertain);
                }
                Ok(())
            })?;
            Ok(Some(event))
        })();
        if result.is_err() {
            self.hold();
        }
        result
    }
    pub fn stop(&mut self, io: &mut impl Registers) -> Result<Progress> {
        if !matches!(
            self.stage,
            Stage::StopDisable | Stage::StopDrain | Stage::Stopped
        ) {
            self.stage = Stage::StopDisable;
        }
        self.progress(io)
    }
    pub fn release(self) -> core::result::Result<&'a mut [[u32; 8]], Self> {
        if self.stage == Stage::Stopped {
            Ok(self.ring.into_storage())
        } else {
            Err(self)
        }
    }
}
#[cfg(test)]
#[path = "fault_buffer_tests.rs"]
mod tests;
