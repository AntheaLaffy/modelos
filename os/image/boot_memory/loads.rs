// SPDX-License-Identifier: MIT
//! Bind original system payloads to the existing Memory copy_range and disk
//! Device/Step. These are initialization copies, never placement commits or
//! a second disk protocol. Data CRC/bootstrap/Ready remain separate consumers.
use super::Scope;
use crate::{
    engine::{Node, Op},
    image::BootSegment,
    memory::{Error, Lease, Move, ObjectMemory, Result},
};
/// One original internal payload initialization, borrowing BOTH original pins.
/// The enclosing Step borrows this exact Move until its real disk fence.
#[must_use = "Keep original source and target pins until the same Step drains"]
pub struct Load<'a> {
    plan: Move,
    source: &'a Lease,
    target: &'a Lease,
    segment: BootSegment,
}
impl<'image, 'storage> Scope<'image, 'storage> {
    /// Count only the actual internal system-disk payloads, excluding arenas
    /// and external Native/Graph model disks.
    pub fn payload_count(&self) -> Result<usize> {
        if !self.complete {
            return Err(Error::Busy);
        }
        self.catalogue
            .ram_count()
            .map(|n| n - self.catalogue.arena_count() as usize)
            .map_err(|_| Error::Invalid)
    }
    /// Build one existing initialization Move, not a relocation or allocation.
    /// `source` is the exact pinned whole selected system namespace at Disk0.
    /// Its capacity must equal the one used to admit this SAME catalogue.
    /// # Safety
    /// The disk Device is the ACTUAL read-only selected system namespace, with
    /// bytes corresponding to this catalogue. Keep source unchanged and target
    /// exclusive/unread until all accepted readers drain, including cancel or
    /// uncertain post. No concurrent overlapping initialization may be posted.
    pub unsafe fn payload<'a, const O: usize, const R: usize>(
        &'a self,
        memory: &ObjectMemory<O, R>,
        source: &'a Lease,
        index: usize,
    ) -> Result<Load<'a>> {
        let slot = self.catalogue.arena_count() as usize + index;
        let descriptor = self.descriptor(slot)?;
        let crate::image::BootRamSource::Segment(number) = descriptor.source else {
            return Err(Error::Invalid);
        };
        let segment = self.catalogue.segment(number).map_err(|_| Error::Invalid)?;
        let target = self.lease(slot)?;
        self.object(memory, slot)?;
        let offset = segment.sector.checked_mul(512).ok_or(Error::Invalid)?;
        let plan = memory.copy_range(&memory.region(source, offset, descriptor.range.bytes), &mut memory.region(target, 0, descriptor.range.bytes))?;
        Ok(Load {
            plan,
            source,
            target,
            segment,
        })
    }
}
impl Load<'_> {
    /// The original Segment names logical checksum bytes, not disk padding.
    pub fn segment(&self) -> BootSegment {
        self.segment
    }
    /// Original source and destination Object identities.
    pub fn objects(&self) -> (crate::resources::ObjectId, crate::resources::ObjectId) {
        (self.source.object(), self.target.object())
    }
    /// Exact original initialization Move for the enclosing disk Op.
    pub fn node(&self, device: usize) -> Node<'_> {
        Node {
            device,
            op: Op::Move { plan: &self.plan },
            gated: false,
        }
    }
    /// The caller has observed the Step's whole completion; this grants no
    /// CRC or GPU/bootstrap readiness by itself.
    pub fn fenced(&self) -> FencedLoad<'_> {
        FencedLoad { load: self }
    }
}
/// Exact disk/Step fence observation, retaining both original pins. CPU alias
/// identity/coherence and logical payload CRC are still required before parsing
/// bootstrap bytes. This observation is not a mapped slice or a Ready grant.
pub struct FencedLoad<'a> {
    load: &'a Load<'a>,
}
impl FencedLoad<'_> {
    /// Original logical payload descriptor; excludes final sector padding.
    pub fn segment(&self) -> BootSegment {
        self.load.segment
    }
    /// Same destination Object identity, for actual mapped CPU alias admission.
    pub fn object(&self) -> crate::resources::ObjectId {
        self.load.target.object()
    }
    /// Actual retained initialization bytes, including final sector padding.
    pub fn transferred_bytes(&self) -> u64 {
        self.load.plan.object().bytes
    }
}

mod verification;
/// Same-fence bounded logical CRC and the original checked target view.
pub use verification::{Verification, VerifiedPayload};
