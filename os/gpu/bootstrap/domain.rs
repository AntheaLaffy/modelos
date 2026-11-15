// SPDX-License-Identifier: MIT
//! Original private-VAS contract, derived from actual sent RPCs and successful
//! live replies. Recorded domain metadata is only an expectation to compare.
use super::super::{gsp::Frame, Error, Result};
fn u32at(b: &[u8], n: usize) -> u32 {
    u32::from_le_bytes(b[n..n + 4].try_into().unwrap())
}
fn u64at(b: &[u8], n: usize) -> u64 {
    u64::from_le_bytes(b[n..n + 8].try_into().unwrap())
}
/// The existing producer's nine-word domain ABI. This value alone is not a
/// physical ownership, mapping, fault-replay or initialized-model grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Domain {
    words: [u64; 9],
}
impl Domain {
    /// Validate original op31 metadata; actual RPC acknowledgements are separate.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != 72 {
            return Err(Error::Invalid);
        }
        let mut words = [0; 9];
        for (w, b) in words.iter_mut().zip(bytes.chunks_exact(8)) {
            *w = u64::from_le_bytes(b.try_into().unwrap());
        }
        let d = Self { words };
        let w = d.words;
        if w[0] != 1
            || w[1] == 0
            || w[1] > u32::MAX as u64
            || w[2] == 0
            || w[2] > u32::MAX as u64
            || w[3] == 0
            || w[3] & 4095 != 0
            || w[4] > 1
            || w[5] != 4096
            || w[6] != (1 << 47) - 4096
            || w[8] == 0
            || (w[7] | w[8]) & 4095 != 0
            || w[7] < 4096
            || w[7] >= 1 << 47
            || w[8] > (1 << 47) - w[7]
        {
            return Err(Error::Invalid);
        }
        Ok(d)
    }
    /// Actual private page-directory physical address and original tier bit
    /// (zero SYS, one VRAM), never an ordinal or guessed canonical bank.
    pub fn root(&self) -> (u64, u64) {
        (self.words[3], self.words[4])
    }
    /// Original client and VAS identities accepted by the live constructor.
    pub fn identity(&self) -> (u32, u32) {
        (self.words[1] as u32, self.words[2] as u32)
    }
    /// The supported original private virtual allocation extent.
    pub fn extent(&self) -> crate::resources::Range {
        crate::resources::Range {
            address: self.words[5],
            bytes: self.words[6],
        }
    }
    /// The explicit constructor's protected table range.
    pub fn protected(&self) -> crate::resources::Range {
        crate::resources::Range {
            address: self.words[7],
            bytes: self.words[8],
        }
    }
}
#[derive(Default)]
pub(super) struct Trace {
    words: [u64; 9],
    alloc: u32,
    root: u32,
    allocated: bool,
    rooted: bool,
    invalid: bool,
}
impl Trace {
    /// Called only AFTER the same prepared request was actually posted.
    pub(super) fn request(&mut self, frame: Frame<'_>) {
        // rpcRmApiAlloc_GSP sets the RPC length to the fixed 64-byte header,
        // declares paramsSize separately and copies params immediately after
        // it. message_queue_cpu.c publishes WHOLE selected 4096-byte elements.
        // Only declared typed parameters within those ACTUALLY sent pages may
        // extend past the logical payload. Never infer authority from padding.
        let p = &frame.bytes()[24..];
        if frame.payload().len() < 64 || self.invalid {
            return;
        }
        let (f, seq, client, parent, object, class) = (
            u32at(p, 12),
            u32at(p, 24),
            u32at(p, 32),
            u32at(p, 36),
            u32at(p, 40),
            u32at(p, 44),
        );
        if f == 0x67 && class == 0x90f1 && p.len() >= 120 {
            if u32at(p, 52) != 56 || u32at(p, 56) != 0 {
                return;
            }
            let a = &p[64..];
            if u32at(a, 0) != 0
                || u32at(a, 4) != 0
                || u64at(a, 8) != (1 << 47) - 4096
                || u64at(a, 16) != 0
                || u64at(a, 24) != 0
                || u32at(a, 32) != 0
                || u64at(a, 40) != 4096
                || u32at(a, 48) != 0
            {
                return;
            }
            if self.words[1] != 0 || client == 0 || object == 0 || seq == 0 {
                self.invalid = true;
                return;
            }
            self.words = [
                1,
                client as u64,
                object as u64,
                0,
                0,
                4096,
                (1 << 47) - 4096,
                0,
                0,
            ];
            self.alloc = seq;
        } else if f == 0x4c && client != 0 && client as u64 == self.words[1] {
            if matches!(object, 0x80180e | 0x801813 | 0x801814) {
                self.invalid = true;
                return;
            }
            if parent as u64 != self.words[2] || object != 0x90f10106 {
                return;
            }
            if p.len() < 112 || self.root != 0 || seq == 0 {
                self.invalid = true;
                return;
            }
            let declared = u32at(p, 48) as usize;
            if u32at(p, 52) != 0
                || declared < 40
                || 72usize
                    .checked_add(declared)
                    .is_none_or(|end| end > p.len())
            {
                self.invalid = true;
                return;
            }
            let a = &p[72..72 + declared];
            let (page, low, high, count) = (
                u64at(a, 8),
                u64at(a, 16),
                u64at(a, 24),
                u32at(a, 32) as usize,
            );
            if !(1..=6).contains(&count)
                || declared < 40 + count * 24
                || !page.is_power_of_two()
                || low & (page - 1) != 0
                || high.checked_add(1).is_none_or(|v| v & (page - 1) != 0)
                || low < 4096
                || low > high
                || high >= 1 << 47
            {
                self.invalid = true;
                return;
            }
            let mut top = None;
            for i in 0..count {
                let level = &a[40 + i * 24..];
                if level[20] != 56 {
                    continue;
                }
                let (address, bytes, aperture) =
                    (u64at(level, 0), u64at(level, 8), u32at(level, 16));
                if top.is_some()
                    || bytes != 16
                    || aperture > 1
                    || address == 0
                    || address & 4095 != 0
                {
                    self.invalid = true;
                    return;
                }
                top = Some((address, aperture as u64));
            }
            let Some((address, tier)) = top else {
                self.invalid = true;
                return;
            };
            self.words[3] = address;
            self.words[4] = tier;
            self.words[7] = low;
            self.words[8] = high + 1 - low;
            self.root = seq;
        }
    }
    /// Only actual received payloads enter here, never recorded expected bytes.
    pub(super) fn reply(&mut self, p: &[u8]) {
        if p.len() < 32 || self.invalid {
            return;
        }
        let (f, seq) = (u32at(p, 12), u32at(p, 24));
        let done = if seq != 0 && seq == self.alloc && f == 0x67 {
            &mut self.allocated
        } else if seq != 0 && seq == self.root && f == 0x4c {
            &mut self.rooted
        } else {
            return;
        };
        if *done || u32at(p, 16) != 0 || u32at(p, 20) != 0 {
            self.invalid = true;
            return;
        }
        *done = true;
    }
    pub(super) fn finish(&self, root: (u64, u64)) -> Result<Domain> {
        if self.invalid || !self.allocated || !self.rooted || (self.words[3], self.words[4]) != root
        {
            return Err(Error::Invalid);
        }
        Ok(Domain { words: self.words })
    }
}
