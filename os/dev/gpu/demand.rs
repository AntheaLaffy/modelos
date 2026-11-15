// SPDX-License-Identifier: MIT
//! First-touch translation and one replay for a batch of declared KV/N-gram
//! targets. Faulted work is still active: no work-fence/Quiescent is fabricated.
//! Storage initialization and tier Moves remain existing Memory/Step work.
use super::*;
use crate::gpu::fault::{Binding, Fault};
use crate::memory::Object;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Kv,
    Ngram,
}
/// Exact published backing after the original data initialization/Move fence.
/// Non-Copy: a different Object/version needs a fresh producing completion.
pub struct DataReady {
    object: Object,
}
impl DataReady {
    /// # Safety
    /// Every byte of this current Object has its model-required initial value
    /// after an actual completed producing Op/Move. No writer remains; retain
    /// the owning Instance/Image/context and backing through map/replay/users.
    pub unsafe fn after_data_fence<const O: usize, const R: usize>(
        memory: &ObjectMemory<O, R>,
        id: ObjectId,
    ) -> Result<Self, Error> {
        let object = memory.get(id)?;
        if object.location.tier == Tier::Disk
            || object.bytes == 0
            || (object.bytes | object.location.address) & (PAGE - 1) != 0
        {
            return Err(Error::Invalid);
        }
        Ok(Self { object })
    }
    pub fn object(&self) -> Object {
        self.object
    }
}
#[derive(Clone, Copy)]
pub struct Context<'a> {
    binding: &'a Binding,
    root: Location,
}
impl<'a> Context<'a> {
    /// # Safety
    /// This is the actual inherited PDB bound to that channel-instance block.
    /// Binding/root/channel/context ownership remains live through every fault,
    /// mapping, replay and original work completion. INST is never guessed PDB.
    pub unsafe fn inherit(binding: &'a Binding, root: Location) -> Result<Self, Error> {
        binding.validate()?;
        if binding.roots == 0
            || root.tier == Tier::Disk
            || root.address & (PAGE - 1) != 0
            || root.address >> 52 != 0
        {
            return Err(Error::Invalid);
        }
        Ok(Self { binding, root })
    }
}
pub trait Replay: Hardware {
    fn replay(&mut self, root: Location) -> Result<Self::Fence, Error>;
}
impl<R: mmu::Ram> Replay for mmu::Mmu<'_, R> {
    fn replay(&mut self, root: Location) -> Result<u64, Error> {
        mmu::Mmu::replay(self, root)
    }
}
#[must_use = "Retain every pending mapping and initialized Object until replay/recovery"]
pub struct Demand<'a, F> {
    context: Context<'a>,
    fault: Fault,
    pending: Option<PendingMap<F>>,
    mapping: Option<Mapping>,
    error: Option<Error>,
    replayed: bool,
}
impl<const T: usize> PageTables<T> {
    /// Only absent translations are written. The SAME map_backing validates
    /// every leaf before publication, retains table Objects, and fences MMU
    /// updates. Existing valid/owned leaf entries are never overwritten.
    /// # Safety
    /// The selected Image declares this exact VA/Object extent as demand KV or
    /// N-gram data with no CPU alternative. This serialized owner exclusively
    /// installs mappings there. All faulted users are held by the real replay
    /// engine; caller does not treat them as quiescent or complete.
    pub unsafe fn first_touch<'a, const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        context: Context<'a>,
        fault: Fault,
        ready: DataReady,
        va: u64,
        role: Role,
    ) -> Result<Demand<'a, H::Fence>, (Error, DataReady)> {
        let check = (|| {
            context.binding.accepts(&fault)?;
            if context.root != self.root {
                return Err(Error::Stale);
            }
            if memory.get(ready.object.id)? != ready.object {
                return Err(Error::Stale);
            }
            if !matches!(
                (role, ready.object.kind),
                (Role::Kv, Kind::KvBlock) | (Role::Ngram, Kind::Tensor)
            ) {
                return Err(Error::Invalid);
            }
            self.check(va, ready.object.bytes)?;
            if fault.address < va || fault.address >= va + ready.object.bytes {
                return Err(Error::Invalid);
            }
            Ok(())
        })();
        if let Err(error) = check {
            return Err((error, ready));
        }
        let object = ready.object;
        let mut granule = PAGE;
        let body = object.bytes & !(LARGE - 1);
        if body != 0 && (va | object.location.address) & (LARGE - 1) == 0 {
            match self.large_slots_available(memory, hw, va, body) {
                Ok(true) => granule = LARGE,
                Ok(false) => {}
                Err(error) => return Err((error, ready)),
            }
        }
        let lease = match memory.pin(object.id) {
            Ok(lease) => lease,
            Err(error) => return Err((error, ready)),
        };
        let result = self.map_backing(memory, hw, object.location, object.bytes, va, granule);
        let mapping = Mapping {
            id: object.id,
            va,
            bytes: object.bytes,
            granule,
            root: self.root,
            lease,
        };
        match result {
            Ok(fence) => Ok(Demand {
                context,
                fault,
                pending: Some(PendingMap { mapping, fence }),
                mapping: None,
                error: None,
                replayed: false,
            }),
            Err(error) => {
                if self.uncertain {
                    // partial hardware publication: reachable owner, never an unpin
                    Ok(Demand {
                        context,
                        fault,
                        pending: None,
                        mapping: Some(mapping),
                        error: Some(error),
                        replayed: false,
                    })
                } else {
                    memory
                        .unpin(mapping.lease)
                        .expect("unpublished first-touch lease");
                    Err((error, ready))
                }
            }
        }
    }
}
impl<F> Demand<'_, F> {
    pub fn fault(&self) -> Fault {
        self.fault
    }
    pub fn uncertain(&self) -> bool {
        self.error.is_some()
    }
    pub fn into_mapping(self) -> Result<Mapping, Self> {
        if self.replayed && self.error.is_none() {
            Ok(self.mapping.unwrap())
        } else {
            Err(self)
        }
    }
    fn map<const T: usize, H: Hardware<Fence = F>>(
        &mut self,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<bool, Error> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let Some(pending) = self.pending.take() else {
            return Ok(self.mapping.is_some());
        };
        match pending.finish(tables, hw) {
            Ok(mapping) => {
                self.mapping = Some(mapping);
                Ok(true)
            }
            Err((error, pending)) => {
                self.pending = Some(pending);
                if error == Error::Busy {
                    Ok(false)
                } else {
                    self.error = Some(error);
                    Err(error)
                }
            }
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Pending,
    Replayed,
}
#[derive(Clone, Copy)]
enum Phase {
    Maps,
    Post,
    Wait,
    Done,
}
/// The caller supplies its charged array of pending demands. One root gets
/// one replay only AFTER every initialization and MMU mapping is ready. An
/// uncertain member retains the whole batch and does not release any mapping.
pub struct Batch<'a, 'b, F> {
    demands: &'a mut [Demand<'b, F>],
    root: Location,
    phase: Phase,
    fence: Option<F>,
    error: Option<Error>,
}
impl<'a, 'b, F> Batch<'a, 'b, F> {
    pub fn new(demands: &'a mut [Demand<'b, F>]) -> Result<Self, Error> {
        let root = demands.first().ok_or(Error::Invalid)?.context.root;
        if demands.iter().any(|d| d.context.root != root || d.replayed) {
            return Err(Error::Stale);
        }
        Ok(Self {
            demands,
            root,
            phase: Phase::Maps,
            fence: None,
            error: None,
        })
    }
    pub fn poll<const T: usize, H: Replay<Fence = F>>(
        &mut self,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<Progress, Error> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if tables.root != self.root {
            return Err(Error::Stale);
        }
        let result = self.advance(tables, hw);
        if let Err(error) = result {
            self.error = Some(error);
        }
        result
    }
    fn advance<const T: usize, H: Replay<Fence = F>>(
        &mut self,
        tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<Progress, Error> {
        match self.phase {
            Phase::Maps => {
                let mut ready = true;
                for demand in self.demands.iter_mut() {
                    ready &= demand.map(tables, hw)?;
                }
                if ready {
                    self.phase = Phase::Post;
                }
            }
            Phase::Post => match hw.replay(self.root) {
                Ok(fence) => {
                    self.fence = Some(fence);
                    self.phase = Phase::Wait;
                }
                Err(Error::Busy) => {}
                Err(error) => return Err(error),
            },
            Phase::Wait => match hw.completed(self.fence.as_ref().unwrap()) {
                Ok(true) => {
                    for demand in self.demands.iter_mut() {
                        demand.replayed = true;
                    }
                    self.phase = Phase::Done;
                    return Ok(Progress::Replayed);
                }
                Ok(false) | Err(Error::Busy) => {}
                Err(error) => return Err(error),
            },
            Phase::Done => return Ok(Progress::Replayed),
        }
        Ok(Progress::Pending)
    }
}
#[cfg(test)]
#[path = "../../../tests/gpu_demand.rs"]
mod tests;
