// SPDX-License-Identifier: MIT
//! NativeAcceptance delivers the original compiler to its registered Instance.
//! The resource Step initializes model state; coherent command Objects need
//! their own real MMU fences. No new GPU packet, Step or owner loop is invented.
use super::resources::Resources;
use crate::{
    models::qwen3::execution::{Binding, NativeRounds},
    gpu::{checkpoint::MappedRange, execution::Flight, page_tables::Mapping, program::Storage},
    memory::{Kind, ObjectId, Tier},
    models::qwen3::{
        native::{
            model::{Forward, Layer},
            workspace::WorkspaceLayout,
        },
        program::StagingLayout,
    },
    platform::{
        gpu::{
            channels::Taken,
            space::{Mapped, Pending, Reservation, Space},
        },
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
struct Slot {
    object: Option<ObjectId>,
    reservation: Option<Reservation>,
    pending: Option<Pending>,
    mapped: Option<Mapped>,
}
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
    slots: *mut Slot,
    refs: *mut &'static Mapping,
    flights: *mut Flight,
    depth: usize,
    compute_units: u32,
    mapped: usize,
    upstream: &'static [&'static Mapping],
    layout: StagingLayout,
    workspace: WorkspaceLayout,
    layers: *mut Layer,
    last_rows: *mut u32,
    forward: *mut Option<Forward<'static>>,
    binding: Option<Binding<'static>>,
    refused_channel: Option<Taken<'static>>,
    failed: Option<Error>,
    mmu_error: Option<crate::memory::Error>,
    instance: u64,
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
        let layout = resources
            .model()
            .native_staging_layout(registry)
            .map_err(|_| (Error::Invalid, None))?;
        let workspace =
            WorkspaceLayout::for_model(resources.model()).map_err(|_| (Error::Invalid, None))?;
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
            workspace,
            layers: ptr::null_mut(),
            last_rows: ptr::null_mut(),
            forward: ptr::null_mut(),
            binding: None,
            refused_channel: None,
            failed: None,
            mmu_error: None,
            instance: resources.instance(),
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
    unsafe fn prepare(
        &mut self,
        resources: &Resources<'static>,
        space: &mut Space<'_>,
    ) -> Result<()> {
        let (slots, end) = place(0, MAPS, size_of::<Slot>(), align_of::<Slot>())?;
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
        let facts = resources.model().facts();
        let (layers, end) = place(
            end,
            facts.layers as usize,
            size_of::<Layer>(),
            align_of::<Layer>(),
        )?;
        let (last, end) = place(
            end,
            facts.batch as usize,
            size_of::<u32>(),
            align_of::<u32>(),
        )?;
        let (forward, end) = place(
            end,
            1,
            size_of::<Option<Forward>>(),
            align_of::<Option<Forward>>(),
        )?;
        self.metadata = Some(
            RamBuffer::allocate(
                4,
                end as u64,
                align_of::<Slot>().max(align_of::<Flight>()) as u64,
            )
            .map_err(|_| Error::Capacity)?,
        );
        let cpu = self.metadata.as_ref().unwrap().pointer();
        self.slots = cpu.add(slots).cast();
        self.refs = cpu.add(refs).cast();
        self.flights = cpu.add(flights).cast();
        self.layers = cpu.add(layers).cast();
        self.last_rows = cpu.add(last).cast();
        self.forward = cpu.add(forward).cast();
        self.forward.write(None);
        for i in 0..facts.layers {
            let l = resources.model().layer(i).map_err(|_| Error::Invalid)?;
            let (k, v) = resources.kv_layer(i)?;
            self.layers.add(i as usize).write(Layer {
                input_norm: l.input_norm.address,
                qkv_weight: l.qkv.address,
                q_norm: l.query_norm.address,
                k_norm: l.key_norm.address,
                k,
                v,
                output_weight: l.output.address,
                post_norm: l.output_norm.address,
                gate_up_weight: l.gate_up.address,
                down_weight: l.down.address,
            });
        }
        ptr::write_bytes(self.last_rows, 0, facts.batch as usize);
        for i in 0..MAPS {
            self.slots.add(i).write(Slot {
                object: None,
                reservation: None,
                pending: None,
                mapped: None,
            });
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
            (*self.slots.add(i)).object = Some(self.arenas[i].as_ref().unwrap().object());
            ptr::write_bytes(self.arenas[i].as_ref().unwrap().pointer(), 0, bytes);
            // Store the charged Object before any fallible VA/MMU operation.
            (*self.slots.add(i)).reservation =
                Some(space.reserve(bytes as u64, 4096).map_err(|e| {
                    self.mmu_error = Some(e);
                    Error::Capacity
                })?);
        }
        let bytes = self
            .workspace
            .bytes
            .checked_add((2 << 20) - 1)
            .map(|n| n & !((2 << 20) - 1))
            .ok_or(Error::Capacity)?;
        (*self.slots.add(2)).object = Some(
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
                match space.map(slot.object.ok_or(Error::State)?, r) {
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
        let rounds = NativeRounds::after_mapping(
            resources.model(),
            resources.registry()?,
            MappedRange::new(self.mapping(2)?, 0, self.workspace.bytes)
                .map_err(|_| Error::Invalid)?,
            core::slice::from_raw_parts(self.layers, resources.model().facts().layers as usize),
            resources.native_inputs()?,
            &*self.forward.cast::<UnsafeCell<Option<Forward>>>(),
            core::slice::from_raw_parts_mut(
                self.last_rows,
                resources.model().facts().batch as usize,
            ),
            resources.kv_slots(),
            self.compute_units,
        )?;
        let readback = resources.take_readback()?;
        let inputs = resources.take_inputs()?;
        let Taken {
            id,
            rm_handle,
            compute,
            channel,
        } = resources.take_channel()?;
        let binding = match Binding::after_activation(
            resources.completed_step()?,
            channel,
            id,
            core::slice::from_raw_parts_mut(self.flights, self.depth),
            resources.model(),
            resources.registry()?,
            storage,
            maps,
            readback,
            inputs,
        ) {
            Ok(b) => b,
            Err((e, channel)) => {
                self.refused_channel = Some(Taken {
                    id,
                    rm_handle,
                    compute,
                    channel,
                });
                return Err(e);
            }
        };
        let binding = match binding.with_native_rounds(rounds) {
            Ok(b) => b,
            Err((e, b)) => {
                self.binding = Some(b);
                return Err(e);
            }
        };
        match crate::engine::owner::bind_image_activation(
            self.instance,
            binding,
            resources.completed_step()?,
        ) {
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
    /// Exact charged command extent, not an executed model Program.
    pub fn layout(&self) -> StagingLayout {
        self.layout
    }
    /// Logical scratch extent covered by this activation's actual Mapping.
    /// Actual live GSP compute count used by the original library recipes.
    pub fn compute_units(&self) -> u32 { self.compute_units }
    pub fn workspace_bytes(&self) -> u64 {
        self.workspace.bytes
    }
    pub fn instance(&self) -> u64 {
        self.instance
    }
    pub fn errors(&self) -> (usize, Option<crate::memory::Error>) {
        (self.mapped, self.mmu_error)
    }
}
