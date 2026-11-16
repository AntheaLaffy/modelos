// SPDX-License-Identifier: MIT
//! NativeAcceptance delivers the original compiler to its registered Instance.
//! The resource Step initializes model state; coherent command Objects need
//! their own real MMU fences. No new GPU packet, Step or owner loop is invented.
use super::resources::Resources;
use crate::{
    model::activation::{BindFailure,ExecutionLayout},
    model::runtime::Binding,
    gpu::{checkpoint::MappedRange, execution::Flight, page_tables::Mapping, program::{StagingLayout, Storage}},
    memory::{Kind, ObjectId, Tier},
    gpu::device::{channels::Taken,space::{Allocation, Space}},
    platform::{
        objects::RamBuffer,
    },
    Error, Result,
};
use core::{
    cell::UnsafeCell,
    mem::{align_of, size_of},
    ptr,
};

// Format roles: descriptors, push/signal and native model scratch.
const MAPS: usize = 3;

fn place(at: usize, count: usize, bytes: usize, alignment: usize) -> Result<(usize, usize)> {
    let start = at
        .checked_add(alignment - 1)
        .map(|n| n & !(alignment - 1))
        .ok_or(Error::Capacity)?;
    let end = count
        .checked_mul(bytes)
        .and_then(|n| start.checked_add(n))
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or(Error::Capacity)?;
    Ok((start, end))
}
fn pages(bytes: usize) -> Result<usize> {
    bytes
        .checked_add(4095)
        .map(|n| n & !4095)
        .ok_or(Error::Capacity)
}
/// Retains every command Object, mapping and refused Binding through recovery.
/// A successful bind transfers the original Channel and compiler to Core only.
#[must_use = "Keep command and Mapping owners through the last accepted reader or actual reset"]
pub struct Acceptance {
    metadata: Option<RamBuffer>,
    arenas: [Option<RamBuffer>; MAPS],
    slots: *mut Allocation,
    refs: *mut &'static Mapping,
    flights: *mut Flight,
    depth: usize,
    compute_units: u32,
    mapped: usize,
    upstream: &'static [&'static Mapping],
    layout: StagingLayout,
    execution: ExecutionLayout,
    reactivation:Option<u64>,
    binding: Option<Binding<'static>>,
    refused_channel: Option<Taken<'static>>,
    failed: Option<Error>,
    mmu_error: Option<crate::memory::Error>,
    instance: u64,
    image_key: u64,
    done: bool,
    started: u64,
}
impl Acceptance {
    /// # Safety
    /// Called by the serialized original entry after Resources' complete Step.
    /// Resources, Space, Code and all upstream Objects remain pinned; this owner
    /// alone may write its coherent command arenas until the accepted Step ends.
    pub unsafe fn new(
        resources: &Resources<'static>,
        space: &mut Space<'_>,
        now: u64,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let upstream = resources.mappings().map_err(|e| (e, None))?;
        let registry = resources.registry().map_err(|e| (e, None))?;
        let execution = resources.model().execution_layout(registry)
            .map_err(|e| (e, None))?;
        let layout = execution.staging();
        let depth = resources.channel_depth();
        let compute_units = resources.compute_units().map_err(|e| (e, None))?;
        let mut this = Self {
            metadata: None,
            arenas: [None, None, None],
            slots: ptr::null_mut(),
            refs: ptr::null_mut(),
            flights: ptr::null_mut(),
            depth,
            compute_units,
            mapped: 0,
            upstream,
            layout,
            execution,
            binding: None,
            reactivation:None,
            refused_channel: None,
            failed: None,
            mmu_error: None,
            instance: resources.instance(),
            image_key: resources.model().facts().key,
            done: false,
            started: now,
        };
        match this.prepare(resources, space) {
            Ok(()) => Ok(this),
            Err(e) => {
                this.failed = Some(e);
                Err((e, Some(this)))
            }
        }
    }
    pub(super) fn reactivation(mut self,ticket:u64)->Self{self.reactivation=Some(ticket);self}
    unsafe fn prepare(
        &mut self,
        resources: &Resources<'static>,
        space: &mut Space<'_>,
    ) -> Result<()> {
        let (slots, end) = place(0, MAPS, size_of::<Allocation>(), align_of::<Allocation>())?;
        let (refs, end) = place(
            end,
            self.upstream
                .len()
                .checked_add(MAPS)
                .ok_or(Error::Capacity)?,
            size_of::<&Mapping>(),
            align_of::<&Mapping>(),
        )?;
        let (flights, end) = place(end, self.depth, size_of::<Flight>(), align_of::<Flight>())?;
        let (arguments, end) = place(end, 1, self.execution.frame().size(), self.execution.frame().align())?;
        self.metadata = Some(
            RamBuffer::allocate(
                4,
                end as u64,
                align_of::<Allocation>().max(align_of::<Flight>()).max(self.execution.frame().align()) as u64,
            )
            .map_err(|_| Error::Capacity)?,
        );
        let cpu = self.metadata.as_ref().unwrap().pointer();
        self.slots = cpu.add(slots).cast();
        self.refs = cpu.add(refs).cast();
        self.flights = cpu.add(flights).cast();
        resources.model().initialize_arguments(
            resources.registry()?,
            core::slice::from_raw_parts_mut(cpu.add(arguments), self.execution.frame().size()),
            resources.kv_range()?,
            resources.kv_stride(),
        )?;
        for i in 0..MAPS {
            self.slots.add(i).write(Allocation::new());
        }
        for i in 0..self.depth {
            self.flights.add(i).write(Flight::FREE);
        }
        let push = self
            .layout
            .push_words
            .checked_mul(4)
            .and_then(|n| n.checked_add(4))
            .ok_or(Error::Capacity)?;
        for (i, bytes) in [self.layout.descriptors, push].into_iter().enumerate() {
            let bytes = pages(bytes)?;
            let ram = RamBuffer::allocate(4, bytes as u64, 4096).map_err(|_| Error::Capacity)?;
            self.arenas[i] = Some(ram);
            (*self.slots.add(i)).id = Some(self.arenas[i].as_ref().unwrap().object());
            ptr::write_bytes(self.arenas[i].as_ref().unwrap().pointer(), 0, bytes);
            // Store the charged Object before any fallible VA/MMU operation.
            (*self.slots.add(i)).reservation =
                Some(space.reserve(bytes as u64, 4096).map_err(|e| {
                    self.mmu_error = Some(e);
                    Error::Capacity
                })?);
        }
        let bytes = self
            .execution
            .workspace_bytes()
            .checked_add((2 << 20) - 1)
            .map(|n| n & !((2 << 20) - 1))
            .ok_or(Error::Capacity)?;
        (*self.slots.add(2)).id = Some(
            space
                .allocate(Kind::Tensor, Tier::Vram, bytes, 2 << 20)
                .map_err(|e| {
                    self.mmu_error = Some(e);
                    Error::Capacity
                })?,
        );
        (*self.slots.add(2)).reservation = Some(space.reserve(bytes, 2 << 20).map_err(|e| {
            self.mmu_error = Some(e);
            Error::Capacity
        })?);
        Ok(())
    }
    unsafe fn mapping(&self, i: usize) -> Result<&'static Mapping> {
        (*self.slots.add(i))
            .mapped
            .as_ref()
            .map(|m| m.mapping())
            .ok_or(Error::State)
    }
    /// Progress only the original MMU tickets, then invoke the canonical bind.
    /// Failure retains the exact pending mappings, Channel or returned Binding.
    /// # Safety
    /// Same serialized pin/exclusion contract as new, through accepted drainage.
    pub unsafe fn poll(
        &mut self,
        resources: &mut Resources<'static>,
        space: &mut Space<'_>,
        now: u64,
    ) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.done {
            return Ok(true);
        }
        let result = self.advance(resources, space, now);
        if let Err(e) = result {
            self.failed = Some(e);
        }
        result
    }
    unsafe fn advance(
        &mut self,
        resources: &mut Resources<'static>,
        space: &mut Space<'_>,
        now: u64,
    ) -> Result<bool> {
        if now.saturating_sub(self.started) > 120_000_000_000 {
            return Err(Error::Quarantined);
        }
        if resources.instance() != self.instance {
            return Err(Error::Stale);
        }
        if self.mapped < MAPS {
            let slot = &mut *self.slots.add(self.mapped);
            if let Some(p) = slot.pending.take() {
                match p.finish(space) {
                    Ok(m) => {
                        slot.mapped = Some(m);
                        self.mapped += 1;
                    }
                    Err((crate::memory::Error::Busy, p)) => {
                        slot.pending = Some(p);
                    }
                    Err((e, p)) => {
                        slot.pending = Some(p);
                        self.mmu_error = Some(e);
                        return Err(Error::Engine);
                    }
                }
            } else {
                let r = slot.reservation.take().ok_or(Error::State)?;
                match space.map(slot.id.ok_or(Error::State)?, r) {
                    Ok(p) => slot.pending = Some(p),
                    Err((e, r)) => {
                        slot.reservation = Some(r);
                        self.mmu_error = Some(e);
                        return Err(Error::Engine);
                    }
                }
            }
            return Ok(false);
        }
        for (i, m) in self.upstream.iter().enumerate() {
            self.refs.add(i).write(*m);
        }
        for i in 0..MAPS {
            self.refs
                .add(self.upstream.len() + i)
                .write(self.mapping(i)?);
        }
        let maps = core::slice::from_raw_parts(self.refs, self.upstream.len() + MAPS);
        let desc = self.arenas[0].as_ref().unwrap();
        let push = self.arenas[1].as_ref().unwrap();
        let signal_offset = push.physical().bytes - 4;
        let storage = Storage {
            descriptors: MappedRange::new(self.mapping(0)?, 0, self.layout.descriptors as u64)
                .map_err(|_| Error::Invalid)?,
            descriptor_bytes: core::slice::from_raw_parts_mut(
                desc.pointer(),
                self.layout.descriptors,
            ),
            push: MappedRange::new(self.mapping(1)?, 0, self.layout.push_words as u64 * 4)
                .map_err(|_| Error::Invalid)?,
            push_words: core::slice::from_raw_parts_mut(
                push.pointer().cast(),
                self.layout.push_words,
            ),
            signal: MappedRange::new(self.mapping(1)?, signal_offset, 4)
                .map_err(|_| Error::Invalid)?,
            signal_cpu: &*push
                .pointer()
                .add(signal_offset as usize)
                .cast::<UnsafeCell<u32>>(),
            value: 1,
            windows: resources.windows()?,
            local: resources.local()?,
            initialize_context: true,
        };
        storage.validate().map_err(|_| Error::Invalid)?;
        // CPU writes to these exact SYS-coherent aliases precede GPPut. No GPU
        // descriptor upload or completion is inferred from zero-filled memory.
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        let scratch = MappedRange::new(self.mapping(2)?, 0, self.execution.workspace_bytes())
            .map_err(|_| Error::Invalid)?;
        let Taken {
            id,
            rm_handle,
            compute,
            channel,
        } = resources.take_channel()?;
        let binding = match resources.model().bind_execution(
            resources.completed_step()?,
            channel,
            id,
            core::slice::from_raw_parts_mut(self.flights, self.depth),
            resources.registry()?,
            storage,
            maps,
            scratch,
            resources.kv_slots(),
            self.compute_units,
        ) {
            Ok(b) => b,
            Err(BindFailure::Channel(e, channel)) => {
                self.refused_channel = Some(Taken {
                    id,
                    rm_handle,
                    compute,
                    channel,
                });
                return Err(e);
            }
            Err(BindFailure::Binding(e,b))=>{self.binding=Some(b);return Err(e)}
        };
        let admitted=match self.reactivation{
            Some(ticket)=>crate::engine::owner::bind_image_reactivation(self.instance,binding,resources.completed_step()?,ticket),
            None=>crate::engine::owner::bind_image_activation(self.instance,binding,resources.completed_step()?),
        };
        match admitted {
            Ok(()) => {
                self.done = true;
                Ok(true)
            }
            Err((e, b)) => {
                self.binding = Some(b);
                Err(e)
            }
        }
    }
    /// True only after the original Instance accepted this real binding.
    pub fn is_complete(&self)->bool{self.done && self.failed.is_none()}
    /// The actual Image identity bound to this same registered Instance.
    pub fn image_key(&self)->u64{self.image_key}
    /// Exact charged command extent, not an executed model Program.
    pub fn layout(&self) -> StagingLayout {
        self.layout
    }
    /// Logical scratch extent covered by this activation's actual Mapping.
    /// Actual live GSP compute count used by the original library recipes.
    pub fn compute_units(&self) -> u32 { self.compute_units }
    pub fn workspace_bytes(&self) -> u64 {
        self.execution.workspace_bytes()
    }
    pub fn instance(&self) -> u64 {
        self.instance
    }
    pub fn errors(&self) -> (usize, Option<crate::memory::Error>) {
        (self.mapped, self.mmu_error)
    }
    /// Retire original allocation/mapping owners after the model detached.
    /// # Safety
    /// All old compiler/CPU views and accepted work have drained; retain this
    /// original frame and every refused owner through uncertainty or reset.
    pub(super) unsafe fn retire(&mut self,space:&mut Space<'_>,next:&mut u64,last:&mut Option<crate::gpu::device::space::Retirement>)->Result<bool>{
        if self.binding.is_some()||self.refused_channel.is_some(){return Err(Error::State)}
        self.done=false;
        if !super::retirement::allocations(self.slots,&mut self.mapped,space,next,last)?{return Ok(false)}
        for owner in &mut self.arenas{super::retirement::buffer(owner)?;}
        super::retirement::buffer(&mut self.metadata)?;
        Ok(true)
    }

}
