// SPDX-License-Identifier: MIT
//! Private-VAS metadata from the original bootstrap producer. The executor
//! checks actual RPC replies before handing this domain to its owner.
use super::super::Result;
/// The existing producer's nine-word domain ABI. This value alone is not a
/// physical ownership, mapping, fault-replay or initialized-model grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Domain {
    words: [u64; 9],
}
impl Domain {
    /// Validate original op31 metadata; actual RPC acknowledgements are separate.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        Ok(Self { words: super::le_words(bytes)? })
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
