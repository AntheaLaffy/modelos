// SPDX-License-Identifier: MIT
//! Qwen3 compiler resources on the one Engine/Step/GpuDevice path.
//! No allocator, IO loop, fake activation or model-specific GPU implementation.
use crate::qwen3::{self, native::model};
pub use crate::qwen3::program::Source;
use core::cell::UnsafeCell;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        channel::Channel,
        execution::GpuDevice,
        page_tables::Mapping,
        entry::DriverWindows,
        launch::LocalStorage,
    },
    image::modules::Registry,
    Error, Image, Phase, Result, Work,
};
pub(crate) mod mtp;
pub mod preparation;
mod runtime;
/// Model requirements and argument initialization for the single Image activation.
pub mod activation;
mod inputs;
pub use inputs::{Inputs, InputsLayout};
mod native_inputs;
pub use native_inputs::NativeInputs;
mod native_rounds;
pub use native_rounds::NativeRounds;
// Read the fenced device result into caller scratch before publishing state.
fn read_cells(cells: &[UnsafeCell<i64>], out: &mut [u32], vocab: u32) -> Result<()> {
    for (index, cell) in cells.iter().enumerate() {
        let value = unsafe { core::ptr::read_volatile(cell.get()) };
        if value < 0 || value >= i64::from(vocab) {
            return Err(Error::Engine);
        }
        out[index] = value as u32;
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn fenced_readback_checks_device_tokens_before_narrowing() {
    let cells = [UnsafeCell::new(0), UnsafeCell::new(999)];
    let mut out = [u32::MAX; 2];
    assert_eq!(read_cells(&cells, &mut out, 1000), Ok(()));
    assert_eq!(out, [0, 999]);
    for invalid in [-1, 1000, i64::MAX] {
        unsafe { *cells[1].get() = invalid };
        assert_eq!(read_cells(&cells, &mut out, 1000), Err(Error::Engine));
    }
}

/// A real fenced model binding. Missing resources cannot be replaced by an
/// envelope or a non-null context.
pub struct Binding<'a> {
    queue_id: u32,
    #[cfg(target_os = "linux")]
    vendor: Option<crate::linux::Vendor<'a>>,
    device: Option<GpuDevice<'a, 'a>>,
    compiler: Compiler<'a>,
    retained: Option<RetainedRound<'a>>,
    in_place_failed: bool,
}
struct Compiler<'a> {
    model: Source<'a>,
    registry: Registry<'a>,
    windows: Option<DriverWindows>,
    local: Option<LocalStorage>,
    mappings: &'a [&'a Mapping],
    stable_preparation: &'a crate::activation::preparation::Preparation<'a>,
    inputs: Inputs<'a>,
}
enum RetainedRound<'a> {
    Target { sampled: bool },
    Mtp(&'a mut mtp::Flight<'a>),
}
impl<'a> Binding<'a> {
    /// Bind the same compiler and Request broker to a vendor-owned CUDA device.
    /// # Safety
    /// The caller retains every vendor allocation and CPU alias through drainage.
    #[cfg(target_os = "linux")]
    pub(crate) unsafe fn after_vendor_activation(
        model: Source<'a>, inputs: Inputs<'a>,
        preparation: &'a crate::activation::preparation::Preparation<'a>, registry: Registry<'a>,
        vendor: crate::linux::Vendor<'a>,
    ) -> Self {
        Self {
            queue_id: 0, device: None, vendor: Some(vendor), retained: None, in_place_failed: false,
            compiler: Compiler {
                model, inputs, stable_preparation: preparation, mappings: &[],
                registry, windows: None, local: None,
            },
        }
    }
    /// # Safety
    /// activation initialized THESE exact code/weights/state/local and channel
    /// resources, including actual device/MMU fences. Per-round metadata is
    /// initialized by its same-Program publication before the first reader. queue_id is
    /// THIS Channel's actual OS/runlist ID, never a model ordinal or doorbell
    /// token inferred from metadata. Model, registry,
    /// mappings and all backing allocations remain pinned through retirement.
    /// queue_id is this Channel's actual OS/runlist ID, not a guessed ordinal
    /// or its doorbell token; the activation owner retains that association.
    /// The supplied dense or hybrid round data belongs to this same model.
    /// Fixed preparation owns every descriptor, command and signal alias.
    /// CPU publication precedes post; no upload
    /// or data initialization is inferred from this constructor. Keep every
    /// resource through accepted work/recovery, including dropping the adapter.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn after_model_activation(
        channel: Channel<'a>,
        queue_id: u32,
        model: Source<'a>,
        registry: Registry<'a>,
        windows: DriverWindows,
        local: LocalStorage,
        mappings: &'a [&'a Mapping],
        inputs: Inputs<'a>,
        preparation: &'a crate::activation::preparation::Preparation<'a>,
    ) -> Self {
        let device = GpuDevice::new(channel);
        Self {
            queue_id,
            #[cfg(target_os = "linux")]
            vendor: None,
            device: Some(device),
            retained: None,
            in_place_failed: false,
            compiler: Compiler {
                model,
                registry,
                windows: Some(windows),
                local: Some(local),
                mappings,
                stable_preparation: preparation,
                inputs,
            },
        }
    }
}
/// Name the dense Step preparation stage that refused, for the diagnostic ring.
fn stage(stage: u64) -> impl Fn(Error) -> Error {
    move |error| {
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        modelos_core::log::note(
            b"ROLE_NATIVE_PREPARE stage=",
            &[(b"", stage), (b" code=", error as u64)],
        );
        let _ = stage;
        error
    }
}

impl<'a> Binding<'a> {
    /// Dense and hybrid share the slot, writer and device handoff.
    fn bind_program_step(
        &mut self, slot: modelos_core::model::program::SlotLease<'a, 'a>,
        mut step: modelos_core::step::Step<'a>, output: &'a [UnsafeCell<i64>],
        arguments: &[u64], mut retained: RetainedRound<'a>,
    ) -> Result<modelos_core::model::program::ProgramStep<'a>> {
        let result = (|| {
        let batch = step.batch();
        let mut slot = Some(slot);
        let bound = if self.device.is_some() {
            let slot = slot.take().unwrap();
            let (program, copies, _) = slot.program.unwrap();
            let (storage, _) = unsafe { self.compiler.stable_preparation.slot_recording_storage(
                &slot, self.compiler.windows.unwrap(), self.compiler.local.unwrap()) };
            if let RetainedRound::Mtp(flight) = &mut retained { flight.timing = storage.timing; }
            Some(unsafe { modelos_core::model::program::bind(program, slot, storage, (copies, &|port| arguments[port]), &[]) }.map_err(stage(7))?)
        } else { None };
        let (sampled, work) = match &retained {
            RetainedRound::Target { sampled } => (*sampled, batch),
            RetainedRound::Mtp(flight) => (flight.round.sampled, &flight.round.work[..batch.len()]),
        };
        let assignments = self.compiler.inputs.assigned;
        for (work, assignment) in work.iter().zip(assignments) {
            assignment.reservation().begin_write(step.id(), work.position);
        }
        let posted = (|| {
            if let Some(bound) = bound.as_ref() {
                self.device.as_mut().unwrap().prepare(unsafe { bound.submission(self.compiler.mappings) }).map_err(stage(9))?;
            }
            step.append(modelos_core::step::Node { device: 0, op: modelos_core::step::Op::Gpu, after: 0 }).map_err(stage(10))
        })();
        if let Err(error) = posted {
            self.clear_prepared()?;
            for assignment in self.compiler.inputs.assigned {
                unsafe { assignment.reservation().release_writer_after_fence() };
            }
            return Err(error);
        }
        self.retained = Some(retained);
        let output = sampled.then_some(&output[..batch.len()]);
        if let Some(bound) = bound { return Ok(unsafe { bound.prepare_step(step, output) }); }
        #[cfg(target_os = "linux")]
        {
            step.seal();
            Ok(modelos_core::model::program::StepTicket::new(step,
                modelos_core::model::program::ProgramBinding::Vendor(slot.take().unwrap()), output))
        }
        #[cfg(not(target_os = "linux"))]
        { unreachable!() }
        })();
        if result.is_err() {
            self.compiler.inputs.retain_indices(&[], 0);
            self.compiler.inputs.assigned = &[];
        }
        result
    }

    /// The idle owner's reservation and token sequence a checkpoint covers.
    fn checkpoint_inputs(
        &self,
        w: Work,
        copy: modelos_core::model::runtime::StateCopy,
    ) -> Result<(&modelos_core::memory::state::kv::KvReservation, &[u32])> {
        let inputs = &self.compiler.inputs;
        let prompt = match copy {
            modelos_core::model::runtime::StateCopy::Restore(_) => inputs.prompt(w),
            _ => inputs.consumed(w)?,
        };
        Ok((inputs.reservation(w), prompt))
    }
    fn clear_prepared(&mut self) -> Result<()> {
        if let Some(device) = self.device.as_mut() { device.clear_prepared()?; }
        #[cfg(target_os = "linux")]
        if let Some(vendor) = self.vendor.as_mut() { vendor.clear()?; }
        Ok(())
    }
    pub(crate) fn is_idle(&self) -> bool {
        #[cfg(target_os = "linux")]
        if self.vendor.is_some() { return self.retained.is_none() && !self.in_place_failed; }
        self.retained.is_none()
            && !self.in_place_failed
            && self.device.as_ref().is_some_and(|device|
                !device.channel().in_flight())
    }
}
