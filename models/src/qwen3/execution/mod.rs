// SPDX-License-Identifier: MIT
//! Qwen3 compiler resources on the one Engine/Step/GpuDevice path.
//! No allocator, IO loop, fake activation or model-specific GPU implementation.
use crate::qwen;
use crate::qwen3::{self, native::model, program::Source};
use core::cell::UnsafeCell;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        channel::Channel,
        execution::{Flight, GpuDevice},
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
    device: Option<GpuDevice<'a, 'a>>,
    compiler: Compiler<'a>,
    retained: Option<RetainedRound<'a>>,
    in_place_failed: bool,
}
struct Compiler<'a> {
    model: Source<'a, 'a>,
    registry: Registry<'a>,
    windows: DriverWindows,
    local: LocalStorage,
    mappings: &'a [&'a Mapping],
    automatic: Option<NativeRounds<'a>>,
    hybrid: Option<crate::qwen3_5::rounds::Rounds<'a>>,
    stable_preparation: &'a crate::activation::preparation::Preparation<'a, preparation::Geometry>,
    inputs: Inputs<'a>,
}
enum RetainedRound<'a> {
    Target { sampled: bool, output: &'a [UnsafeCell<i64>] },
    Mtp(&'a mut mtp::Flight<'a>),
}
impl<'a> Binding<'a> {
    /// Bind the complete hybrid model and its live round data before load.
    /// Context and preparation already own every resource this compiler borrows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn after_hybrid_activation(
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        model: &'a crate::qwen::binding::Model<'a, crate::qwen::binding::Hybrid<'a>>,
        rounds: crate::qwen3_5::rounds::Rounds<'a>,
        registry: Registry<'a>,
        windows: DriverWindows,
        local: LocalStorage,
        mappings: &'a [&'a Mapping],
        inputs: Inputs<'a>,
        preparation: &'a crate::activation::preparation::Preparation<'a, preparation::Geometry>,
    ) -> Self {
        let mut binding = Self::after_model_activation(
            channel,
            queue_id,
            flights,
            Source::Hybrid(model),
            registry,
            windows,
            local,
            mappings,
            inputs,
            preparation,
        );
        binding.compiler.hybrid = Some(rounds);
        binding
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
    /// Fixed preparation owns every descriptor, command and signal alias.
    /// CPU publication precedes post; no upload
    /// or data initialization is inferred from this constructor. Keep every
    /// resource through accepted work/recovery, including dropping the adapter.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn after_activation(
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        model: &'a qwen::binding::Model<'a>,
        registry: Registry<'a>,
        windows: DriverWindows,
        local: LocalStorage,
        mappings: &'a [&'a Mapping],
        inputs: Inputs<'a>,
        preparation: &'a crate::activation::preparation::Preparation<'a, preparation::Geometry>,
        rounds: NativeRounds<'a>,
    ) -> Self {
        let mut binding = Self::after_model_activation(
            channel,
            queue_id,
            flights,
            Source::Qwen(model),
            registry,
            windows,
            local,
            mappings,
            inputs,
            preparation,
        );
        binding.compiler.automatic = Some(rounds);
        binding
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn after_model_activation(
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        model: Source<'a, 'a>,
        registry: Registry<'a>,
        windows: DriverWindows,
        local: LocalStorage,
        mappings: &'a [&'a Mapping],
        inputs: Inputs<'a>,
        preparation: &'a crate::activation::preparation::Preparation<'a, preparation::Geometry>,
    ) -> Self {
        let device = GpuDevice::new(channel, flights);
        Self {
            queue_id,
            device: Some(device),
            retained: None,
            in_place_failed: false,
            compiler: Compiler {
                model,
                registry,
                windows,
                local,
                mappings,
                automatic: None,
                hybrid: None,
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
    pub(crate) fn prompt_rows(&self) -> u32 {
        if self.compiler.model.hybrid() {
            self.compiler
                .model
                .facts()
                .rows
                .min(crate::qwen3_5::workspace::PROMPT_WAVE_ROWS)
        } else {
            u32::MAX
        }
    }
    pub(crate) fn prepare_program_step(
        &mut self,
        phase: Phase,
        step: modelos_core::step::Step<'a>,
        plan: (
            modelos_core::engine::policy::batch::BatchIntent<'_>,
            modelos_core::model::program::SlotLease<'a, 'a>,
        ),
    ) -> Result<modelos_core::model::program::ProgramStep<'a>> {
        let batch = step.batch();
        let preparation = self.compiler.stable_preparation;
        let (intent, slot) = plan;
        if self.compiler.model.hybrid() {
            return self.prepare_hybrid_program(phase, step, (intent, slot));
        }
        let rounds = self.compiler.automatic.ok_or(Error::State)?;
        let output_range = slot.storage().readback;
        let (mut forward, last_rows, sampled) =
            unsafe { rounds.prepare(&self.compiler, phase, batch, output_range) }.map_err(stage(1))?;
        let assignments = unsafe {
            self.compiler
                .inputs
                .prepare_assignments(batch, rounds.inputs.kv)
        }
        .map_err(stage(2))?;
        let prepared = (|| unsafe {
            let (source, cpu) = preparation.slot_rows(&slot).map_err(stage(3))?;
            let upload = rounds.inputs.prepare_in(
                &self.compiler, &mut forward, batch, assignments, source, cpu,
            ).map_err(stage(4))?;
            let (_, output) = preparation.slot_readback(&slot).map_err(stage(5))?;
            let (_, cpu) = preparation.step_storage(&slot)?;
            let cpu = cpu.add(crate::activation::preparation::StepStorage::new::<()>(1).bytes);
            let count = 1 + if sampled && forward.phase == 0 && batch.len() > 1 { batch.len() } else { 0 };
            let ports = core::slice::from_raw_parts_mut(cpu.cast(), count);
            let program = preparation.record_dense(
                rounds.model, &forward, last_rows, self.compiler.registry,
                &slot, &upload, self.compiler.windows, self.compiler.local, sampled, ports,
            ).map_err(stage(6))?;
            let copies = core::slice::from_raw_parts_mut(cpu.cast::<modelos_core::gpu::program::CopyOperands>(), count);
            copies[0] = modelos_core::gpu::program::CopyOperands {
                source: upload.source.address(), destination: upload.destination.address(), bytes: upload.bytes,
            };
            let bytes = u64::from(forward.hidden_size) * 2;
            for i in 1..count {
                copies[i] = modelos_core::gpu::program::CopyOperands {
                    source: forward.hidden + u64::from(last_rows[i-1]) * bytes,
                    destination: forward.selected + (i-1) as u64 * bytes, bytes: bytes as u32,
                };
            }
            Ok((program, &*copies, output))
        })();
        let step = prepared.and_then(|(program, copies, output)| {
            self.bind_target_step(program, slot, copies, step, output, sampled)
        });
        if step.is_err() {
            unsafe { self.compiler.inputs.clear_assignments() };
        }
        step
    }

    /// Same slot, writer and device preparation for every retained target Program.
    #[allow(clippy::too_many_arguments)]
    fn bind_target_step(
        &mut self,
        program: &'a modelos_core::model::program::InstalledProgram<'a>,
        slot: modelos_core::model::program::SlotLease<'a, 'a>,
        copies: &[modelos_core::gpu::program::CopyOperands],
        step: modelos_core::step::Step<'a>,
        output: &'a [UnsafeCell<i64>],
        sampled: bool,
    ) -> Result<modelos_core::model::program::ProgramStep<'a>> {
        let batch = step.batch();
        let preparation = self.compiler.stable_preparation;
        let step_layout = crate::activation::preparation::StepStorage::new::<()>(1);
        let (step_area, step_cpu) = unsafe { preparation.step_storage(&slot) }?;
        let (storage, _) = unsafe {
            preparation.slot_recording_storage(&slot, self.compiler.windows, self.compiler.local)
        }.map_err(stage(7))?;
        let bound = unsafe {
            modelos_core::model::program::bind(program, slot, storage, (copies, &[]), &[])
        }.map_err(stage(7))?;

        let output = &output[..batch.len()];
        let assignments = self.compiler.inputs.assignments();
        let submission = unsafe { bound.submission(self.compiler.mappings) }.map_err(stage(8))?;
        let serial = step.id();
        let key = bound.key();

        let compute = modelos_core::step::Node {
            device: 0,
            op: modelos_core::step::Op::Gpu {
                program: key.program,
                segment: key.segment,
                bindings: key.bindings,
            },
            after: 0,
        };
        for (work, assignment) in batch.iter().zip(assignments) {
            assignment
                .reservation()
                .begin_write(serial, work.position, work.count);
        }
        if let Err(error) = self.device.as_mut().unwrap().prepare(submission) {
            for assignment in assignments {
                unsafe { assignment.reservation().release_writer_after_fence() };
            }
            return Err(stage(9)(error));
        }
        let destination = unsafe {
            step_cpu
                .add(step_layout.nodes)
                .cast::<modelos_core::step::Node<'a>>()
        };
        unsafe { destination.write(compute) };
        let nodes = unsafe { core::slice::from_raw_parts(destination, 1) };
        let prepared_step: modelos_core::model::program::ProgramStep<'a> = match unsafe {
            bound.prepare_step(
                step,
                nodes,
                sampled.then_some(output),
            )
        } {
            Ok(step) => step,
            Err((error, bound)) => {
                self.device.as_mut().unwrap().clear_prepared()?;
                for assignment in assignments {
                    unsafe { assignment.reservation().release_writer_after_fence() };
                }
                drop(bound);
                return Err(stage(10)(error));
            }
        };
        self.retained = Some(RetainedRound::Target {
            sampled,
            output,
        });
        Ok(prepared_step)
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
    pub(crate) fn is_idle(&self) -> bool {
        self.retained.is_none()
            && !self.in_place_failed
            && self.device.as_ref().is_some_and(|device|
                device.in_flight() == 0 && !device.channel().in_flight())
    }
}

fn kv_error(error: modelos_core::memory::Error) -> Error {
    match error {
        modelos_core::memory::Error::Missing | modelos_core::memory::Error::Invalid => Error::Invalid,
        modelos_core::memory::Error::Capacity | modelos_core::memory::Error::NoSpace => {
            Error::Capacity
        }
        modelos_core::memory::Error::Busy => Error::State,
        modelos_core::memory::Error::Uncertain => Error::Engine,
    }
}
