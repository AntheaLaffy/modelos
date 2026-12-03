// SPDX-License-Identifier: MIT
//! Serialized Instance ports over the one runtime registry.
use crate::engine::{objects::*, policy::batch::ReadySnapshot};
/// The step engine a registered Instance drives.
pub use crate::step::Gpu;
impl Gpu<'_> {
    pub fn set_placement(&mut self, table: crate::engine::policy::abi::Placement) {
        self.table = table;
        if let Some(native) = self.native.as_mut() {
            native.set_placement(table)
        }
    }
    pub fn submit_batch(
        &mut self,
        _instance: u64,
        order: crate::engine::policy::batch::RowPolicy,
        work: &mut [Work],
        ready: &mut [crate::engine::policy::batch::ReadyRequest],
        info: impl Fn(Handle) -> (Work, u64),
        policy: &mut crate::engine::policy::loaded::Policy,
        inputs: &crate::engine::policy::loaded::Inputs,
    ) -> Result<Option<(Phase, usize, usize)>> {
        self.prepare_step(order, work, ready, info, policy, inputs, false)?;
        let Some((phase, first, _)) = self.planned_slot.as_ref() else { return Ok(None) };
        let (phase, first, count) = (*phase, *first, self.program_planner.as_ref().unwrap().intent().entries.len());
        self.post_gpu(phase, &work[..count], policy, inputs).map(|()| Some((phase, count, first)))
    }
    pub(crate) fn prepare_step(
        &mut self,
        order: crate::engine::policy::batch::RowPolicy,
        work: &mut [Work], ready: &mut [crate::engine::policy::batch::ReadyRequest],
        info: impl Fn(Handle) -> (Work, u64),
        policy: &mut crate::engine::policy::loaded::Policy,
        inputs: &crate::engine::policy::loaded::Inputs,
        predecessor: bool,
    ) -> Result<()> {
        if self.planned_slot.is_some() { return Ok(()); }
        let Some(native) = self.native.as_mut() else { return Ok(()) };
        let Some(mut slot) = native.program_slots(predecessor).and_then(|slots| slots.reserve()) else { return Ok(()) };
        let planner = self.program_planner.as_mut().unwrap();
        let Some((phase, count, first)) = planner.order(work, ready, order, info) else { return Ok(()) };
        let (work, ready) = (&mut work[..count], &mut ready[..count]);
        policy.draft(&mut **native, work, ready, inputs);
        let (demand_count, budget) = native
            .program_facts(phase, work, ready, &mut self.program_demands, &mut self.program_limits)?;
        let snapshot = ReadySnapshot {
            ready_requests: ready,
            pass_demands: &self.program_demands[..demand_count],
        };
        self.program_planner.as_mut().unwrap().plan_next(&snapshot, budget)?;
        let selected = self.program_planner.as_ref().unwrap().intent().select(work, ready);
        if selected == 0 { return Ok(()); }
        let first = if work[..selected].iter().any(|w| w.handle.slot as usize == first) {
            first
        } else { work[0].handle.slot as usize };
        for (w, entry) in work.iter_mut().zip(self.program_planner.as_ref().unwrap().intent().entries) {
            w.count = entry.useful_tokens;
        }
        native.prepare_program_step(phase, &work[..selected], &mut slot)?;
        self.planned_slot = Some((phase, first, slot));
        Ok(())
    }
    pub fn channel(&self) -> i32 {
        self.native
            .as_ref()
            .map_or(-1, |native| native.queue_id() as i32)
    }
    pub fn start_prefix_publish(&mut self, w: Work, scope: u64) -> Result<PrefixPublish> {
        let ticket = self.serial + 1;
        let native = self.native.as_ref().ok_or(Error::State)?;
        let result = match self.prefix.start_save(&**native, w, scope, ticket) {
            Ok(result) => result,
            Err(Error::Capacity) => PrefixPublish::Skipped,
            Err(error) => return Err(error),
        };
        if matches!(result, PrefixPublish::Pending(_)) {
            self.serial = ticket;
        }
        Ok(result)
    }
    pub fn start_prefix_restore(
        &mut self,
        w: Work,
        prompt: &[u32],
        scope: u64,
    ) -> Result<PrefixRestore> {
        let ticket = self.serial + 1;
        let result = self.prefix.start_restore(w, prompt, scope, ticket)?;
        if matches!(result, PrefixRestore::Pending(_)) {
            self.serial = ticket;
        }
        Ok(result)
    }


    pub fn unload(&mut self) -> Result<()> {
        self.prefix.invalidate()?;
        self.release_model()
    }
}
pub(crate) mod loading;
pub use registry::instance_name;
/// Instance-lifetime registry, serialized by the model owner.
pub mod registry;


/// The first live Instance, or `None` while none is registered.
///
/// The registry's own cursor is (id, state, channel) tuples an Instance
/// manages; a caller that wants to serve the boot's Image asks this, not the
/// table.
pub unsafe fn first_instance() -> Option<u64> {
    registry::next(0).ok().flatten().map(|info| info.id)
}

/// Create an Instance from the Image alone: no C context, no source copy.
///
/// The boot knows three things about the Image - its header, its directory
/// and the bytes its weights occupy - and those are every word the envelope,
/// the identity and the name need. `weights` is what the model's weights
/// occupy in each tier; a caller that has parsed the model knows it.
///
/// # Safety
/// Serialized owner; a fresh registry entry is Activating until its own
/// activation completes. Runtime creation uses this same registration path.
pub unsafe fn create_from_image(
    envelope: &crate::image::Envelope,
    publishes_prefix: bool,
    name: &[u8],
    weights: u64,
    policy: Policy,
    copy: bool,
) -> Result<u64> {
    let image = Image::declared(envelope, weights, publishes_prefix)?.named(name)?;
    let key = image.key();
    registry::prepare(key, policy, copy, |_| Ok((key, image)))
}


/// Retire the Instance; `State` while any request is still live.
pub unsafe fn stop_for(instance: u64) -> Result<()> {
    let s = registry::get(instance)?;
    if s.accounting().live != 0 {
        return Err(Error::State);
    }
    if s.state() == InstanceState::Ready {
        s.quiesce()?;
    }
    s.retire()
}
/// Flush every registered Instance's cached prefixes, which is what the
/// SGLang dialect's `POST /flush_cache` means to a single-service boot.
///
/// A C-era build served exactly one Instance and flushed it. A registry with
/// several Instances is flushed across all of them, so a client that resets
/// the cache before a batch gets one answer covering what it can address. An
/// Instance that is not `Ready` has nothing cached to hide and is skipped;
/// any other refusal is the caller's error.
pub unsafe fn flush_all_prefixes() -> Result<()> {
    for (_, _, instance) in registry::entries() {
        match instance.map_or(Ok(()), |instance| instance.flush_prefix()) {
            Ok(()) | Err(Error::State) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Catalogue source geometry published for control clients.
pub use crate::image::activation::registration::Source;

pub const SOURCE_ROWS: usize = 8;
static mut SOURCES: [Source; SOURCE_ROWS] = [Source {
    slot: 0,
    device: 0,
    bytes: 0,
}; SOURCE_ROWS];
static mut SOURCE_COUNT: usize = 0;

/// Record one enumerated source. Called once per Image, in catalogue order.
pub unsafe fn publish_source(source: Source) {
    let at = SOURCE_COUNT;
    if at >= SOURCE_ROWS {
        return;
    }
    SOURCES[at] = source;
    SOURCE_COUNT = at + 1;
}

/// The sources enumerated so far, in catalogue order.
pub fn sources() -> &'static [Source] {
    unsafe { core::slice::from_raw_parts((&raw const SOURCES).cast::<Source>(), SOURCE_COUNT) }
}

/// Existing Instance lifecycle commands, serialized by the serving owner.
#[derive(Clone, Copy)]
pub enum Management {
    State,
    Park,
    Activate,
    FlushPrefix,
}
/// Issue or inspect a placement operation. Success reports its CURRENT state;
/// accepting a command never reports an outstanding MMU/disk copy as complete.
pub fn manage(id: u64, action: Management) -> Result<registry::Info> {
    unsafe {
        let instance = registry::get(id)?;
        match action {
            Management::State => (),
            Management::FlushPrefix => instance.flush_prefix()?,
            Management::Park => match instance.state() {
                // The park pressure takes (`Instance::park_idle`): an idle
                // Ready Instance parks, one holding a Request is refused.
                InstanceState::Ready => {
                    if !instance.park_idle()? {
                        return Err(Error::State);
                    }
                }
                InstanceState::Drained => {
                    instance.park()?;
                }
                InstanceState::Parking | InstanceState::Retained => (),
                _ => return Err(Error::State),
            },
            Management::Activate => match instance.state() {
                InstanceState::Retained => instance.activate()?,
                InstanceState::Restoring | InstanceState::Ready => (),
                // An unloaded Instance keeps its entry, as the C's single
                // service did: its `0` state is "unloaded", not "gone", and the
                // scene reads that row before it loads again. `activate`
                // reloads it and posts the same resident placement a parked
                // model uses.
                InstanceState::Retired => instance.activate()?,
                _ => return Err(Error::State),
            },
        }
        Ok(registry::Info {
            id,
            image: registry::image_key(id)?,
            state: registry::state_code(instance.state()),
            live: instance.accounting().live,
            copy: registry::is_copy(id),
        })
    }
}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod budget_tests;
#[cfg(test)]
#[path = "loading_tests.rs"]
mod loading_tests;

/// Load, relocate and attach a policy shared object to a registered
/// Instance (`server::http::Route::PolicyObject`), between Steps.
///
/// The object is what the control port's body carried: built against
/// `policy::abi`, exporting `mos_policy_version` and `mos_policy`. The
/// Instance refuses while a Flight holds its tables, and a refusal retains
/// nothing.
///
/// # Safety
/// The owner core runs this between two engine passes, so the registry entry
/// is live and no Flight is being posted for it on another core.
pub unsafe fn attach_policy(
    instance: u64,
    bytes: &[u8],
) -> crate::Result<(u64, u32, crate::engine::policy::abi::Placement)> {
    let object = alloc::boxed::Box::new(crate::engine::policy::loaded::Policy::new(bytes)?);
    let size = object.bytes() as u64;
    let version = object.version();
    let live = registry::get(instance)?;
    live.attach_policy(object)?;
    Ok((size, version, live.policy_table()))
}
