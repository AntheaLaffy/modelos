// SPDX-License-Identifier: MIT
//! Shared coherent DMA entry protocol for C369 faults and C365 access counts.
//! VALID releases the entry. PUT is a cursor/status word, not a DMA fence.
use crate::platform::mmio::Registers;
use crate::resources::{Error, Result};
use core::{
    ptr,
    sync::atomic::{fence, Ordering},
};
pub struct DmaRing<'a> {
    words: &'a mut [[u32; 8]],
    get: usize,
    pending: Option<[u32; 8]>,
}
impl<'a> DmaRing<'a> {
    /// # Safety
    /// Charged coherent pinned Object bytes, exclusively CPU-consumed and not
    /// reused until producer disable/drain. GPU owns only entries with VALID=0.
    pub unsafe fn bind(
        words: &'a mut [[u32; 8]],
        get: usize,
    ) -> Self {
        Self {
            words,
            get,
            pending: None,
        }
    }
    pub fn entries(&self) -> usize {
        self.words.len()
    }
    pub fn get(&self) -> usize {
        self.get
    }
    pub fn pending(&self) -> Option<[u32; 8]> {
        self.pending
    }
    /// Only a disabled and drained producer allows resetting old VALID bits.
    /// # Safety
    /// The caller has the actual producer disable+DMA-drain proof for all bytes.
    pub unsafe fn reset(&mut self, get: usize) -> Result<()> {
        if get >= self.entries() {
            return Err(Error::Invalid);
        }
        for word in self.words.iter_mut() {
            for value in word {
                ptr::write_volatile(value, 0);
            }
        }
        fence(Ordering::Release);
        self.get = get;
        self.pending = None;
        Ok(())
    }
    /// An empty coherent ring needs no BAR read. VALID publishes DMA;
    /// PUT supplies device status and bounds before a complete entry is used.
    pub fn take<T>(
        &mut self,
        io: &mut impl Registers,
        (put, get): (u64, u64),
        (index_mask, status_mask): (u32, u32),
        decode: impl FnOnce([u32; 8]) -> Result<T>,
    ) -> Result<Option<T>> {
        let at = self.words.as_ptr().wrapping_add(self.get);
        let info = unsafe { ptr::read_volatile(ptr::addr_of!((*at)[7])) };
        if self.pending.is_none() && info & (1 << 31) == 0 {
            return Ok(None);
        }
        let put = io.read32(put)?;
        if put & status_mask != 0 || (put & index_mask) as usize >= self.entries() {
            return Err(Error::Uncertain);
        }
        let words = match self.pending {
            Some(words) => words,
            None => {
                fence(Ordering::Acquire);
                let mut words = [0; 8];
                for (i, word) in words.iter_mut().enumerate() {
                    *word = unsafe { ptr::read_volatile(ptr::addr_of!((*at)[i])) };
                }
                if words[7] != info {
                    return Err(Error::Uncertain);
                }
                self.pending = Some(words);
                words
            }
        };
        let event = decode(words)?;
        // Retain the entry and old cursor until the device confirms GET.
        let next = (self.get + 1) % self.entries();
        unsafe {
            ptr::write_volatile(
                ptr::addr_of_mut!((*self.words.as_mut_ptr().add(self.get))[7]),
                words[7] & !(1 << 31),
            );
        }
        fence(Ordering::Release);
        if io.write32(get, next as u32).is_err()
            || !io.read32(get).is_ok_and(|value| value & index_mask == next as u32)
        {
            return Err(Error::Uncertain);
        }
        self.get = next;
        self.pending = None;
        Ok(Some(event))
    }
    /// Returns the still-held buffer to an explicit device recovery owner.
    /// It grants no right to reuse its bytes or fabricate completed work.
    pub fn into_storage(self) -> &'a mut [[u32; 8]] {
        self.words
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Default)]
    struct Port { put: u32, get: u32, reads: usize, fail_ack: bool }
    impl Registers for Port {
        fn read32(&mut self, offset: u64) -> Result<u32> {
            self.reads += 1;
            match offset { 0 => Ok(self.put), 4 => Ok(self.get), _ => Err(Error::Invalid) }
        }
        fn write32(&mut self, offset: u64, value: u32) -> Result<()> {
            if self.fail_ack { return Err(Error::Uncertain); }
            assert_eq!(offset, 4);
            self.get = value;
            Ok(())
        }
    }
    fn take(ring: &mut DmaRing<'_>, port: &mut Port) -> Result<Option<[u32; 8]>> {
        ring.take(port, (0, 4), (0xfffff, 0xc0000000), Ok)
    }
    #[test]
    fn valid_put_ack_failure_and_wrap_have_separate_ownership() {
        unsafe {
            let mut words = [[0u32; 8]; 2];
            let at = words.as_mut_ptr();
            let mut ring = DmaRing::bind(&mut words, 1);
            let mut port = Port::default();
            assert_eq!(take(&mut ring, &mut port), Ok(None));
            assert_eq!(port.reads, 0);
            ptr::write_volatile(ptr::addr_of_mut!((*at.add(1))[7]), 0xc0000082);
            port.put = 1;
            assert_eq!(take(&mut ring, &mut port).unwrap().unwrap()[7], 0xc0000082);
            assert_eq!((ring.get(), port.get, port.reads), (0, 0, 2));
            ptr::write_volatile(ptr::addr_of_mut!((*at)[7]), 0x80000001);
            port.put = 0;
            port.fail_ack = true;
            assert_eq!(take(&mut ring, &mut port), Err(Error::Uncertain));
            assert_eq!(ring.get(), 0);
            assert!(ring.pending().is_some());
            port.fail_ack = false;
            assert_eq!(take(&mut ring, &mut port).unwrap().unwrap()[7], 0x80000001);
            assert_eq!((ring.get(), port.get), (1, 1));
            let reads = port.reads;
            assert_eq!(take(&mut ring, &mut port), Ok(None));
            assert_eq!(port.reads, reads);
        }
    }
    #[test]
    fn producer_overflow_preserves_valid_and_output() {
        unsafe {
            let mut words = [[0u32; 8]; 1];
            words[0][7] = 1 << 31;
            let at = words.as_ptr();
            let mut ring = DmaRing::bind(&mut words, 0);
            let mut port = Port { put: 1 << 30, ..Port::default() };
            assert_eq!(take(&mut ring, &mut port), Err(Error::Uncertain));
            assert_eq!(ptr::read_volatile(ptr::addr_of!((*at)[7])), 1 << 31);
            assert!(ring.pending().is_none());
            port.put = 1;
            assert_eq!(take(&mut ring, &mut port), Err(Error::Uncertain));
            assert_eq!(ptr::read_volatile(ptr::addr_of!((*at)[7])), 1 << 31);
        }
    }
}
