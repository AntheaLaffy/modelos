// SPDX-License-Identifier: MIT
//! Runtime activation requests. This is control data for the original owner
//! stages, not a device loop or a second Instance/resource registry.
use super::{registry, Header};
use crate::{Error, InstanceState, Policy, Result};
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Queued,
    Loading,
    Ready,
    Failed,
}
impl State {
    pub fn name(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Failed => "failed",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Operation {
    pub operation: u64,
    pub source: u64,
    pub instance: u64,
    pub state: State,
    pub status: u32,
    pub copy: bool,
    pub class: crate::engine::policy::schedule::Class,
    /// None keeps the registry default or a retained Instance's current share.
    pub vram_share: Option<u64>,
}
#[derive(Clone, Copy)]
struct Image {
    source: u64,
    key: u64,
    name: &'static [u8],
}
pub enum Select<'a> {
    First,
    Key(u64),
    Name(&'a [u8]),
}
pub(crate) struct Queue {
    images: Vec<Image>,
    operations: Vec<Operation>,
}
impl Queue {
    pub const fn new() -> Self {
        Self {
            images: Vec::new(),
            operations: Vec::new(),
        }
    }
    pub fn publish(&mut self, source: u64, key: u64, name: &'static [u8]) -> Result<()> {
        if source == 0 || key == 0 || name.is_empty() {
            return Err(Error::Invalid);
        }
        if let Some(old) = self.images.iter().find(|row| row.source == source) {
            return if old.key == key && old.name == name {
                Ok(())
            } else {
                Err(Error::Stale)
            };
        }
        self.images.try_reserve(1).map_err(|_| Error::Capacity)?;
        self.images.push(Image { source, key, name });
        Ok(())
    }
    pub fn copy(&mut self, source: Option<u64>) -> Result<Operation> {
        self.copy_classified(source, crate::engine::policy::schedule::Class::default())
    }
    pub fn copy_classified(
        &mut self,
        source: Option<u64>,
        class: crate::engine::policy::schedule::Class,
    ) -> Result<Operation> {
        self.copy_configured(source, class, None)
    }
    pub fn copy_configured(
        &mut self,
        source: Option<u64>,
        class: crate::engine::policy::schedule::Class,
        vram_share: Option<u64>,
    ) -> Result<Operation> {
        let source = match source {
            Some(source) => self.images.iter().find(|row| row.source == source),
            None => self.images.first(),
        }
        .ok_or(Error::Stale)?
        .source;
        self.post(source, true, class, vram_share)
    }
    pub fn load(&mut self, select: Select<'_>) -> Result<Operation> {
        let source = self
            .images
            .iter()
            .find(|row| match select {
                Select::First => true,
                Select::Key(key) => row.key == key,
                Select::Name(name) => row.name == name,
            })
            .ok_or(Error::Stale)?
            .source;
        if let Some(old) = self.operations.iter().find(|op| {
            op.source == source && !op.copy && matches!(op.state, State::Queued | State::Loading)
        }) {
            return Ok(*old);
        }
        self.post(
            source,
            false,
            crate::engine::policy::schedule::Class::default(),
            None,
        )
    }
    fn post(
        &mut self,
        source: u64,
        copy: bool,
        class: crate::engine::policy::schedule::Class,
        vram_share: Option<u64>,
    ) -> Result<Operation> {
        let operation = u64::try_from(self.operations.len())
            .map_err(|_| Error::Capacity)?
            .checked_add(1)
            .ok_or(Error::Capacity)?;
        self.operations
            .try_reserve(1)
            .map_err(|_| Error::Capacity)?;
        let op = Operation {
            operation,
            source,
            copy,
            class,
            vram_share,
            instance: 0,
            state: State::Queued,
            status: 0,
        };
        self.operations.push(op);
        Ok(op)
    }
    fn at(&self, id: u64) -> Result<usize> {
        let index =
            usize::try_from(id.checked_sub(1).ok_or(Error::Stale)?).map_err(|_| Error::Stale)?;
        self.operations
            .get(index)
            .filter(|op| op.operation == id)
            .ok_or(Error::Stale)?;
        Ok(index)
    }
    pub fn get(&self, id: u64) -> Result<Operation> {
        Ok(self.operations[self.at(id)?])
    }
    pub fn next(&self) -> Option<Operation> {
        self.operations
            .iter()
            .find(|op| op.state == State::Queued)
            .copied()
    }
    pub fn begin(&mut self, id: u64) -> Result<()> {
        let at = self.at(id)?;
        let op = &mut self.operations[at];
        if op.state != State::Queued {
            return Err(Error::State);
        }
        op.state = State::Loading;
        Ok(())
    }
    /// Registration alone leaves the original Instance in Activating.
    pub unsafe fn register(
        &mut self,
        id: u64,
        header: Header<'_>,
        name: &[u8],
        weights: u64,
        policy: Policy,
    ) -> Result<u64> {
        let at = self.at(id)?;
        let op = self.operations[at];
        if op.state != State::Loading || op.instance != 0 {
            return Err(Error::State);
        }
        let image = self
            .images
            .iter()
            .find(|row| row.source == op.source)
            .ok_or(Error::Stale)?;
        let key = match header {
            Header::Native(h) => h.key,
            Header::Graph(h) => h.key,
        };
        if image.key != key || image.name != name {
            return Err(Error::Stale);
        }
        let instance = super::create_from_image_kind(header, name, weights, policy, op.copy)?;
        registry::set_workload_class(instance, op.class)?;
        if let Some(bytes) = op.vram_share {
            registry::set_vram_share(instance, bytes)?;
        }
        self.operations[at].instance = instance;
        Ok(instance)
    }
    pub unsafe fn complete(&mut self, id: u64) -> Result<()> {
        let at = self.at(id)?;
        let op = self.operations[at];
        if op.state != State::Loading || registry::get(op.instance)?.state() != InstanceState::Ready
        {
            return Err(Error::State);
        }
        self.operations[at].state = State::Ready;
        Ok(())
    }
    pub fn fail(&mut self, id: u64, error: Error) -> Result<()> {
        let at = self.at(id)?;
        self.operations[at].state = State::Failed;
        self.operations[at].status = error as u32;
        Ok(())
    }
}

static mut QUEUE: Queue = Queue::new();
/// All ports below are serialized by the same owner core as the registry.
pub(crate) unsafe fn publish(source: u64, key: u64, name: &'static [u8]) -> Result<()> {
    (&mut *core::ptr::addr_of_mut!(QUEUE)).publish(source, key, name)
}
pub fn post_image_copy(source: Option<u64>) -> Result<Operation> {
    unsafe { (&mut *core::ptr::addr_of_mut!(QUEUE)).copy(source) }
}
pub fn post_image_copy_classified(
    source: Option<u64>,
    class: crate::engine::policy::schedule::Class,
) -> Result<Operation> {
    unsafe { (&mut *core::ptr::addr_of_mut!(QUEUE)).copy_classified(source, class) }
}
pub fn post_image_copy_configured(
    source: Option<u64>,
    class: crate::engine::policy::schedule::Class,
    vram_share: u64,
) -> Result<Operation> {
    unsafe {
        (&mut *core::ptr::addr_of_mut!(QUEUE)).copy_configured(source, class, Some(vram_share))
    }
}
pub fn load_image(select: Select<'_>) -> Result<Operation> {
    unsafe { (&mut *core::ptr::addr_of_mut!(QUEUE)).load(select) }
}
pub fn load_operation(id: u64) -> Result<Operation> {
    unsafe { (&*core::ptr::addr_of!(QUEUE)).get(id) }
}
pub(crate) unsafe fn next() -> Option<Operation> {
    (&*core::ptr::addr_of!(QUEUE)).next()
}
pub(crate) unsafe fn begin(id: u64) -> Result<()> {
    (&mut *core::ptr::addr_of_mut!(QUEUE)).begin(id)
}
pub(crate) unsafe fn register(
    id: u64,
    header: Header<'_>,
    name: &[u8],
    weights: u64,
    policy: Policy,
) -> Result<u64> {
    (&mut *core::ptr::addr_of_mut!(QUEUE)).register(id, header, name, weights, policy)
}
pub(crate) unsafe fn complete(id: u64) -> Result<()> {
    (&mut *core::ptr::addr_of_mut!(QUEUE)).complete(id)
}
pub(crate) unsafe fn fail(id: u64, error: Error) {
    let _ = (&mut *core::ptr::addr_of_mut!(QUEUE)).fail(id, error);
}
