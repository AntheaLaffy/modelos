// SPDX-License-Identifier: MIT
//! Shared coherent DMA entry protocol for C369 faults and C365 access counts.
//! VALID releases the entry. PUT is a cursor/status word, not a DMA fence.
use crate::resources::{Error, Result};
use core::{
    ptr,
    sync::atomic::{fence, Ordering},
};
pub struct DmaRing<'a> {
    words: &'a mut [[u32; 8]],
    get: usize,
    held: bool,
    pending: Option<[u32; 8]>,
}
impl<'a> DmaRing<'a> {
    /// # Safety
    /// Charged coherent pinned Object bytes, exclusively CPU-consumed and not
    /// reused until producer disable/drain. GPU owns only entries with VALID=0.
    pub unsafe fn bind(
        words: &'a mut [[u32; 8]],
        get: usize,
    ) -> core::result::Result<Self, (Error, &'a mut [[u32; 8]])> {
        if words.is_empty() || get >= words.len() {
            return Err((Error::Invalid, words));
        }
        Ok(Self {
            words,
            get,
            held: false,
            pending: None,
        })
    }
    pub fn entries(&self) -> usize {
        self.words.len()
    }
    pub fn get(&self) -> usize {
        self.get
    }
    pub fn uncertain(&self) -> bool {
        self.held
    }
    pub fn pending(&self) -> Option<[u32; 8]> {
        self.pending
    }
    pub fn hold(&mut self) {
        self.held = true;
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
        self.held = false;
        self.pending = None;
        Ok(())
    }
    /// status_mask and index_mask belong to the actual producer's register ABI.
    pub fn peek(
        &mut self,
        put: u32,
        index_mask: u32,
        status_mask: u32,
    ) -> Result<Option<[u32; 8]>> {
        if self.held {
            return Err(Error::Uncertain);
        }
        if put & status_mask != 0 || (put & index_mask) as usize >= self.entries() {
            self.hold();
            return Err(Error::Uncertain);
        }
        if self.pending.is_some() {
            return Ok(self.pending);
        }
        let at = self.words.as_ptr().wrapping_add(self.get);
        let info = unsafe { ptr::read_volatile(ptr::addr_of!((*at)[7])) };
        if info & (1 << 31) == 0 {
            return Ok(None);
        }
        fence(Ordering::Acquire);
        let mut words = [0; 8];
        for (i, word) in words.iter_mut().enumerate() {
            *word = unsafe { ptr::read_volatile(ptr::addr_of!((*at)[i])) };
        }
        if words[7] != info {
            self.hold();
            return Err(Error::Uncertain);
        }
        self.pending = Some(words);
        Ok(Some(words))
    }
    /// Clear VALID before the actual GET store. Keep the complete entry and
    /// old cursor until its acknowledgement succeeds; failed MMIO is held.
    pub fn acknowledge(&mut self, write_get: impl FnOnce(u32) -> Result<()>) -> Result<()> {
        if self.held {
            return Err(Error::Uncertain);
        }
        let words = self.pending.ok_or(Error::Invalid)?;
        let next = (self.get + 1) % self.entries();
        unsafe {
            ptr::write_volatile(
                ptr::addr_of_mut!((*self.words.as_mut_ptr().add(self.get))[7]),
                words[7] & !(1 << 31),
            );
        }
        fence(Ordering::Release);
        if write_get(next as u32).is_err() {
            self.hold();
            return Err(Error::Uncertain);
        }
        self.get = next;
        self.pending = None;
        Ok(())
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
    #[test]
    fn valid_put_ack_failure_and_wrap_have_separate_ownership() {
        unsafe {
            let mut words = [[0u32; 8]; 2];
            let at = words.as_mut_ptr();
            let mut ring = DmaRing::bind(&mut words, 1).map_err(|e| e.0).unwrap();
            assert_eq!(ring.peek(0, 0xfffff, 0xc0000000), Ok(None));
            ptr::write_volatile(ptr::addr_of_mut!((*at.add(1))[7]), 0xc0000082);
            assert_eq!(
                ring.peek(1, 0xfffff, 0xc0000000).unwrap().unwrap()[7],
                0xc0000082
            );
            ring.acknowledge(|get| {
                assert_eq!(get, 0);
                Ok(())
            })
            .unwrap();
            assert_eq!(ring.get(), 0);
            ptr::write_volatile(ptr::addr_of_mut!((*at)[7]), 0x80000001);
            assert!(ring.peek(0, 0xfffff, 0xc0000000).unwrap().is_some());
            assert_eq!(
                ring.acknowledge(|_| Err(Error::Uncertain)),
                Err(Error::Uncertain)
            );
            assert_eq!(ring.get(), 0);
            assert!(ring.pending().is_some());
            assert_eq!(ring.peek(0, 0xfffff, 0xc0000000), Err(Error::Uncertain));
        }
    }
    #[test]
    fn producer_overflow_preserves_valid_and_output() {
        unsafe {
            let mut words = [[0u32; 8]; 1];
            words[0][7] = 1 << 31;
            let at = words.as_ptr();
            let mut ring = DmaRing::bind(&mut words, 0).map_err(|e| e.0).unwrap();
            assert_eq!(
                ring.peek(1 << 30, 0xfffff, 0xc0000000),
                Err(Error::Uncertain)
            );
            assert_eq!(ptr::read_volatile(ptr::addr_of!((*at)[7])), 1 << 31);
            assert!(ring.pending().is_none());
        }
    }
}
