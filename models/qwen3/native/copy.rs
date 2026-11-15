// SPDX-License-Identifier: MIT
//! SGLang's int64 small-copy specialization used to reset sampling counters.
//! The selected entry has three fields, but only field0 is launched. The
//! source and destination are contiguous int64 tensors, not four-byte counters:
//! callers must own the complete returned byte extent through the GPU fence.
use crate::models::qwen3::native::{Error, Result};

#[repr(C)]
pub struct CounterCopy {
    pub source: u64,
    pub destination: u64,
    pub rows: u32,
    pub reserved: u32,
}
#[repr(C)]
pub struct CopyLaunch {
    pub data: [u8; 112],
    pub ranges: [[u32; 2]; 20],
    pub count: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
    pub bytes: u64,
}
impl CopyLaunch {
    pub fn argument(&self, index: usize) -> Result<&[u8]> {
        if index >= self.count as usize {
            return Err(Error::Arguments);
        }
        let [at, bytes] = *self.ranges.get(index).ok_or(Error::Arguments)?;
        self.data
            .get(at as usize..at.checked_add(bytes).ok_or(Error::Bounds)? as usize)
            .ok_or(Error::Bounds)
    }
}
impl CounterCopy {
    pub fn build(&self) -> Result<CopyLaunch> {
        if self.rows == 0 || self.rows > 8192 || self.reserved != 0 {
            return Err(Error::Invalid);
        }
        let bytes = u64::from(self.rows) * 8;
        let end = |address: u64| -> Result<u64> {
            // These are tensor addresses; QMD/push low-address constraints do
            // not apply. Match the witnessed 16-byte pointer specialization.
            if address == 0 || address & 15 != 0 {
                return Err(Error::Invalid);
            }
            let end = address.checked_add(bytes).ok_or(Error::Bounds)?;
            if end > 1 << 57 {
                return Err(Error::Bounds);
            }
            Ok(end)
        };
        let source_end = end(self.source)?;
        let destination_end = end(self.destination)?;
        if self.source != self.destination
            && self.source < destination_end
            && self.destination < source_end
        {
            return Err(Error::Invalid);
        }
        let mut launch = CopyLaunch {
            data: [0; 112],
            ranges: [[0; 2]; 20],
            count: 20,
            grid: [1, self.rows.div_ceil(256), 1],
            block: [128, 1, 1],
            dynamic_shared: 0,
            bytes,
        };
        launch.data[..8].copy_from_slice(&self.source.to_le_bytes());
        launch.data[24..32].copy_from_slice(&self.destination.to_le_bytes());
        launch.data[48..52].copy_from_slice(&self.rows.to_le_bytes());
        launch.data[60..64].copy_from_slice(&self.rows.to_le_bytes());
        launch.data[64..68].copy_from_slice(&1u32.to_le_bytes());
        launch.data[68..72].copy_from_slice(&1u32.to_le_bytes());
        for i in 0..6 {
            launch.ranges[i] = [i as u32 * 8, 8];
        }
        for i in 6..18 {
            launch.ranges[i] = [48 + (i as u32 - 6) * 4, 4];
        }
        launch.ranges[18] = [96, 8];
        launch.ranges[19] = [104, 8];
        Ok(launch)
    }
}
