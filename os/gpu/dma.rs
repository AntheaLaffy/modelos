// SPDX-License-Identifier: MIT
//! CAB5 virtual-address linear copy on an owner-selected channel.
//! Subchannel 4 selects CE methods, not a runlist. The same words serve the
//! compute-attached CE or the independent COPY(4) channel inherited from boot;
//! the owner selects and leases that channel before posting.
//! Register fields follow NVIDIA clc8b5.h/clcab5.h; subchannel 4 follows
//! cla06fsubch.h. Like UVM's CE path, a separate SYS-flushing semaphore
//! release follows the non-pipelined transfer. Never use physical CE writes.
use crate::gpu::{channel::PUSH_WORD_LIMIT, Error, Result};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DmaCopy {
    pub source: u64,
    pub destination: u64,
    pub release: u64,
    pub bytes: u32,
    pub value: u32,
}

fn interval(address: u64, bytes: u64) -> Result<(u64, u64)> {
    let end = address.checked_add(bytes).ok_or(Error::Bounds)?;
    if address == 0 || end > 1 << 57 {
        return Err(Error::Bounds);
    }
    Ok((address, end))
}
fn overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}
fn method(offset: u32, count: u32) -> u32 {
    0x20000000 | (count << 16) | (4 << 13) | (offset / 4)
}

/// Original CAB5 semaphore report followed by SYS flush. Timestamp reports
/// write16 bytes (time in the second u64); ordinary releases write one word.
/// Matching NVIDIA UVM hopper_ce_semaphore_timestamp, without a transfer,
/// replacement kernel, host wait or WFI. The caller retains the exact extent.
pub fn semaphore(address: u64, value: u32, timestamp: bool) -> Result<[u32; 8]> {
    let bytes = if timestamp { 16 } else { 4 };
    if address & (bytes - 1) != 0 {
        return Err(Error::Invalid);
    }
    interval(address, bytes)?;
    Ok([
        method(0, 1),
        0xcab5,
        method(0x240, 3),
        (address >> 32) as u32,
        address as u32,
        value,
        method(0x300, 1),
        (1 << 26) | (1 << 2) | ((if timestamp { 2 } else { 1 }) << 3),
    ])
}

impl DmaCopy {
    /// Caller retains both mapped extents, command storage and the exclusive
    /// channel lease through the real GPU release, including timeout/error.
    /// Virtual non-overlap cannot detect physical aliases: the owner must
    /// exclude those too. This only builds words; it submits no GPU work.
    /// Transfers larger than u32::MAX need separately fenced bounded chunks.
    pub fn build(&self) -> Result<[u32; 17]> {
        if self.bytes == 0 || self.release & 3 != 0 {
            return Err(Error::Invalid);
        }
        let source = interval(self.source, self.bytes as u64)?;
        let destination = interval(self.destination, self.bytes as u64)?;
        let release = interval(self.release, 4)?;
        if overlap(source, destination) || overlap(release, source) || overlap(release, destination)
        {
            return Err(Error::Invalid);
        }
        let disable_plc = 1 << 26;
        Ok([
            method(0, 1),
            0xcab5,
            method(0x400, 4),
            (self.source >> 32) as u32,
            self.source as u32,
            (self.destination >> 32) as u32,
            self.destination as u32,
            method(0x418, 1),
            self.bytes,
            // Non-pipelined, pitch to pitch, virtual to virtual, no remap.
            method(0x300, 1),
            disable_plc | 2 | (1 << 7) | (1 << 8),
            method(0x240, 3),
            (self.release >> 32) as u32,
            self.release as u32,
            self.value,
            // No data transfer, one-word semaphore, SYS flush before release.
            method(0x300, 1),
            disable_plc | (1 << 2) | (1 << 3),
        ])
    }
}

const TRANSFER_WORDS: usize = 11;
const RELEASE_WORDS: usize = 6;

/// Command words for one ordered or pipelined GPFIFO entry, including release.
pub fn batch_words(copies: usize) -> Result<usize> {
    if copies == 0 {
        return Err(Error::Invalid);
    }
    copies
        .checked_mul(TRANSFER_WORDS)
        .and_then(|n| n.checked_add(RELEASE_WORDS))
        .filter(|&words| words < PUSH_WORD_LIMIT as usize)
        .ok_or(Error::Bounds)
}

/// Ordered transfers in one CE pushbuffer with one final SYS-flushing release.
/// The final item's completion is the batch completion. Transfers may depend
/// on earlier transfers (including a download before overwriting its source).
/// The owner retains every source, destination and command through that fence.
/// Validation completes before any output is written.
pub fn batch(copies: &[DmaCopy], out: &mut [u32]) -> Result<usize> {
    encode_batch(copies.iter().copied(), out)
}

pub(super) fn encode_batch(
    copies: impl ExactSizeIterator<Item = DmaCopy> + DoubleEndedIterator + Clone,
    out: &mut [u32],
) -> Result<usize> {
    let count = copies.len();
    let words = batch_words(count)?;
    if words > out.len() {
        return Err(Error::Bounds);
    }
    let tail = copies.clone().next_back().ok_or(Error::Invalid)?;
    let completed = |copy: DmaCopy| DmaCopy {
        release: tail.release,
        value: tail.value,
        ..copy
    };
    // Protect the final release against every transfer before writing commands.
    for copy in copies.clone() {
        completed(copy).build()?;
    }
    for (i, copy) in copies.enumerate() {
        let packet = completed(copy).build()?;
        let at = i * TRANSFER_WORDS;
        out[at..at + TRANSFER_WORDS].copy_from_slice(&packet[..TRANSFER_WORDS]);
    }
    out[count * TRANSFER_WORDS..words].copy_from_slice(&tail.build()?[TRANSFER_WORDS..]);
    Ok(words)
}

/// Like `batch`, for transfers that do not depend on each other (distinct destinations, no source
/// overwritten by a later transfer): each is a PIPELINED CE transfer, so consecutive copies overlap,
/// and the one final SYS-flushing release still follows all of them.
pub fn batch_pipelined(copies: &[DmaCopy], out: &mut [u32]) -> Result<usize> {
    let words = batch(copies, out)?;
    for i in 0..copies.len() {
        // The LAUNCH_DMA word of transfer i: DATA_TRANSFER_TYPE 2 (non-pipelined) becomes 1 (pipelined).
        let at = (i + 1) * TRANSFER_WORDS - 1;
        out[at] = (out[at] & !3) | 1;
    }
    Ok(words)
}

/// CAB5 NONE+SYS timestamp release to an owner-held sixteen-byte signal.
/// This publishes no work and supplies no lifetime or completion receipt.
pub fn timestamp_pushbuffer(address: u64) -> Result<[u32; 8]> {
    semaphore(address, 1, true).map_err(|_| Error::Invalid)
}

/// Add one owner-selected release1 to an unpublished QMDv5. Preserve release0,
/// dependency edges and every unrelated field. An occupied release1 is never
/// overwritten: its reader can still own a ring or timestamp signal.
pub fn secondary_release(
    qmd: &mut [u32; 96],
    address: u64,
    value: u32,
    timestamp: bool,
) -> Result<()> {
    let alignment = if timestamp { 15 } else { 3 };
    if address == 0
        || address & alignment != 0
        || address >= 1 << 57
        || (qmd[14] >> 20) & 15 != 5
        || qmd[9] & (1 << 16) != 0
    {
        return Err(Error::Invalid);
    }
    qmd[9] = (qmd[9] & 0xffff) | ((if timestamp { 9 } else { 11 }) << 16);
    qmd[24..28].copy_from_slice(&[address as u32, (address >> 32) as u32, value, 0]);
    Ok(())
}

#[cfg(test)]
mod rendezvous_tests {
    use super::*;
    #[test]
    fn batch_charge_respects_the_gpfifo_word_limit() {
        let limit = PUSH_WORD_LIMIT as usize;
        let largest = (limit - 1 - RELEASE_WORDS) / TRANSFER_WORDS;
        assert_eq!(
            batch_words(largest),
            Ok(largest * TRANSFER_WORDS + RELEASE_WORDS)
        );
        assert_eq!(batch_words(largest + 1), Err(Error::Bounds));
        assert_eq!(batch_words(0), Err(Error::Invalid));
    }

    #[test]
    fn secondary_preserves_primary_and_refuses_a_live_reader() {
        let mut qmd = [0u32; 96];
        qmd[9] = 11 | 512;
        qmd[14] = 5 << 20;
        qmd[15] = 0x2000;
        qmd[16] = 5;
        qmd[17] = 71;
        let before = qmd;
        secondary_release(&mut qmd, 0x1fffffff0170, 23, false).unwrap();
        assert_eq!(&qmd[15..18], &before[15..18]);
        assert_eq!(&qmd[24..28], &[0xffff0170, 0x1fff, 23, 0]);
        let occupied = qmd;
        assert!(secondary_release(&mut qmd, 0x10000, 1, true).is_err());
        assert_eq!(qmd, occupied);
        for address in [0, 0x10001, 1 << 57] {
            let mut qmd = before;
            assert!(secondary_release(&mut qmd, address, 1, true).is_err());
            assert_eq!(qmd, before);
            assert!(timestamp_pushbuffer(address).is_err());
        }
        let mut qmd = before;
        secondary_release(&mut qmd, 0x1fffffff0100, 1, true).unwrap();
        assert_eq!(qmd[9], (9 << 16) | 11 | 512);
        assert_eq!(
            timestamp_pushbuffer(0x1fffffff0100).unwrap()[3..6],
            [0x1fff, 0xffff0100, 1]
        );
    }
}
