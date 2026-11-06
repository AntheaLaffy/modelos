// SPDX-License-Identifier: MIT
//! Adapter to the no-RM post-boot C interface in m3/runtime.h.
use super::{Error, Hardware, Location, Tier};
extern "C" {
    fn m3_gpu_read_u64(address: u64, tier: u32, value: *mut u64) -> i32;
    fn m3_gpu_write_u64(address: u64, tier: u32, value: u64) -> i32;
    fn m3_gpu_read_words(address: u64, tier: u32, values: *mut u64, count: u32) -> i32;
    fn m3_gpu_write_words(address: u64, tier: u32, values: *const u64, count: u32) -> i32;
    fn m3_gpu_flush() -> i32;
    fn m3_gpu_invalidate_post(root: u64, tier: u32, fence: *mut u64) -> i32;
    fn m3_gpu_invalidate_poll(fence: u64) -> i32;
}
fn result(code: i32) -> Result<(), Error> {
    match code {
        0 => Ok(()),
        -11 => Err(Error::Busy),
        -22 => Err(Error::Invalid),
        _ => Err(Error::Uncertain),
    }
}
pub struct KernelHardware(());
impl KernelHardware {
    /// # Safety
    /// Bring-up must have completed and this instance must have exclusive
    /// ownership of the MMIO and GSP paths for its lifetime. No other core or
    /// driver may submit MMU invalidations through the same aperture.
    pub unsafe fn new() -> Self {
        Self(())
    }
}
impl Hardware for KernelHardware {
    type Fence = u64;
    fn read(&mut self, at: Location) -> Result<u64, Error> {
        if at.tier == Tier::Disk {
            return Err(Error::Invalid);
        }
        let mut value = 0;
        result(unsafe { m3_gpu_read_u64(at.address, at.tier as u32, &mut value) })?;
        Ok(value)
    }
    fn write(&mut self, at: Location, value: u64) -> Result<(), Error> {
        if at.tier == Tier::Disk {
            return Err(Error::Invalid);
        }
        result(unsafe { m3_gpu_write_u64(at.address, at.tier as u32, value) })
    }
    fn read_entries(&mut self, at: Location, values: &mut [u64]) -> Result<(), Error> {
        if at.tier == Tier::Disk || values.len() > 512 {
            return Err(Error::Invalid);
        }
        result(unsafe {
            m3_gpu_read_words(
                at.address,
                at.tier as u32,
                values.as_mut_ptr(),
                values.len() as u32,
            )
        })
    }
    fn write_entries(&mut self, at: Location, values: &[u64]) -> Result<(), Error> {
        if at.tier == Tier::Disk || values.len() > 512 {
            return Err(Error::Invalid);
        }
        result(unsafe {
            m3_gpu_write_words(
                at.address,
                at.tier as u32,
                values.as_ptr(),
                values.len() as u32,
            )
        })
    }
    fn zero_table(&mut self, at: Location) -> Result<(), Error> {
        self.write_entries(at, &[0; 512])
    }
    fn flush(&mut self) -> Result<(), Error> {
        result(unsafe { m3_gpu_flush() })
    }
    fn invalidate(&mut self, root: Location) -> Result<u64, Error> {
        if root.tier == Tier::Disk {
            return Err(Error::Invalid);
        }
        let mut fence = 0;
        result(unsafe { m3_gpu_invalidate_post(root.address, root.tier as u32, &mut fence) })?;
        Ok(fence)
    }
    fn completed(&mut self, fence: &u64) -> Result<bool, Error> {
        match unsafe { m3_gpu_invalidate_poll(*fence) } {
            0 => Ok(false),
            1 => Ok(true),
            n => {
                result(n)?;
                Err(Error::Invalid)
            }
        }
    }
}
