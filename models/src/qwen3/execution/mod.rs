// SPDX-License-Identifier: MIT
//! Qwen3 compiler resources on the one Engine/Step/GpuDevice path.
//! No allocator, IO loop, fake activation or model-specific GPU implementation.
use crate::qwen3::{self, native::model, program::Source};
use core::cell::UnsafeCell;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        channel::Channel,
        execution::{Flight, GpuDevice},
        page_tables::Mapping,
        program::Storage,
    },
    image::modules::Registry,
    Error, Image, Phase, Result, Work,
};
pub(crate) mod mtp;
pub mod preparation;
mod runtime;
pub use runtime::RuntimeSlot;
/// Model requirements and argument initialization for the single Image activation.
pub mod activation;
mod inputs;
pub use inputs::{Inputs, InputsLayout};
mod native_inputs;
pub use native_inputs::NativeInputs;
mod native_rounds;
pub use native_rounds::NativeRounds;
fn validate_cells(cells: &[UnsafeCell<i64>], vocab: u32) -> Result<()> {
    for cell in cells {
        let value = unsafe { core::ptr::read_volatile(cell.get()) };
        if value < 0 || value >= i64::from(vocab) {
            return Err(Error::Engine);
        }
    }
    Ok(())
}
// Whole-batch validate already succeeded before Commit. The unsafe frame
// contract excludes any other writer until this accepted Step retires.
fn read_cells(cells: &[UnsafeCell<i64>], out: &mut [u32]) {
    for (value, cell) in out.iter_mut().zip(cells) {
        *value = unsafe { core::ptr::read_volatile(cell.get()) } as u32;
    }
}

/// A real fenced model binding. Missing resources cannot be replaced by an
/// envelope or a non-null context.
pub struct Binding<'a> {
    queue_id: u32,
    device: GpuDevice<'a, 'a>,
    compiler: Compiler<'a>,
}
struct Compiler<'a> {
    model: Source<'a, 'a>,
    registry: Registry<'a>,
    storage: Storage<'a>,
    mappings: &'a [&'a Mapping],
    automatic: Option<NativeRounds<'a>>,
    hybrid: Option<crate::qwen3_5::rounds::Rounds<'a>>,
    stable_preparation: &'a crate::activation::preparation::Preparation<'a, preparation::Geometry>,
    inputs: Inputs<'a>,
}
pub(crate) struct Native<'a> {
    pub(crate) queue_id: u32,
    pub(crate) device: GpuDevice<'a, 'a>,
    compiler: Compiler<'a>,
    retained: Option<RetainedRound<'a>>,
    in_place_failed: bool,
}
enum RetainedRound<'a> {
    Target { sampled: bool, output: &'a [UnsafeCell<i64>] },
    Mtp(&'a mut mtp::Flight<'a>),
}
impl<'a> Binding<'a> {
    /// Bind the complete hybrid model and its live round data before load.
    /// Refusal returns the original Channel; no partial Binding escapes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn after_hybrid_activation(
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        model: &'a crate::qwen3_5::Model<'a>,
        rounds: crate::qwen3_5::rounds::Rounds<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        inputs: Inputs<'a>,
        preparation: &'a crate::activation::preparation::Preparation<'a, preparation::Geometry>,
    ) -> core::result::Result<Self, (Error, Channel<'a>)> {
        let mut binding = Self::after_model_activation(
            channel,
            queue_id,
            flights,
            Source::Hybrid(model),
            registry,
            storage,
            mappings,
            inputs,
            preparation,
        )?;
        binding.compiler.hybrid = Some(rounds);
        Ok(binding)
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
    /// descriptor_bytes is the actual coherent source alias when Storage names
    /// a descriptor upload, otherwise the descriptor Mapping's CPU alias.
    /// push_words/signal_cpu are the actual coherent command aliases.
    /// CPU publication precedes post; no upload
    /// or data initialization is inferred from this constructor. Keep every
    /// resource through accepted work/recovery, including dropping the adapter.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn after_activation(
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        model: &'a qwen3::Model<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        inputs: Inputs<'a>,
        preparation: &'a crate::activation::preparation::Preparation<'a, preparation::Geometry>,
        rounds: NativeRounds<'a>,
    ) -> core::result::Result<Self, (Error, Channel<'a>)> {
        let mut binding = Self::after_model_activation(
            channel,
            queue_id,
            flights,
            Source::Qwen(model),
            registry,
            storage,
            mappings,
            inputs,
            preparation,
        )?;
        binding.compiler.automatic = Some(rounds);
        Ok(binding)
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn after_model_activation(
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        model: Source<'a, 'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        inputs: Inputs<'a>,
        preparation: &'a crate::activation::preparation::Preparation<'a, preparation::Geometry>,
    ) -> core::result::Result<Self, (Error, Channel<'a>)> {
        let device = GpuDevice::new(channel, &[], flights);
        Ok(Self {
            queue_id,
            device,
            compiler: Compiler {
                model,
                registry,
                storage,
                mappings,
                automatic: None,
                hybrid: None,
                stable_preparation: preparation,
                inputs,
            },
        })
    }
    pub(crate) fn load(self) -> Native<'a> {
        Native {
            queue_id: self.queue_id,
            device: self.device,
            compiler: self.compiler,
            retained: None,
            in_place_failed: false,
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

impl<'a> Native<'a> {
    fn detach(self) -> core::result::Result<Channel<'a>, (Error, Self)> {
        let Native {
            queue_id,
            device,
            compiler,
            retained,
            in_place_failed,
        } = self;
        match device.into_channel() {
            Ok(channel) => {
                drop(compiler);
                Ok(channel)
            }
            Err(device) => Err((
                Error::Engine,
                Native {
                    queue_id,
                    device,
                    compiler,
                    retained,
                    in_place_failed,
                },
            )),
        }
    }

    /// Recover the original binding if Instance admission refuses a fresh load.
    /// This path has not prepared or submitted any model Program.
    pub(crate) fn into_binding(self) -> Binding<'a> {
        debug_assert!(self.is_idle());
        Binding {
            queue_id: self.queue_id,
            device: self.device,
            compiler: self.compiler,
        }
    }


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
        batch: &'a [Work],
        id: modelos_core::model::program::StepId,
        plan: (
            modelos_core::engine::policy::batch::BatchIntent<'_>,
            modelos_core::model::program::SlotLease<'a, 'a>,
        ),
    ) -> Result<modelos_core::model::program::ProgramStep<'a>> {
        let preparation = self.compiler.stable_preparation;
        let (intent, slot) = plan;
        if self.compiler.model.hybrid() {
            return self.prepare_hybrid_program(phase, batch, id, (intent, slot));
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
            let cpu = cpu.add(crate::activation::preparation::StepStorage::new::<()>(1)?.bytes);
            let count = 1 + if sampled && forward.phase == 0 && batch.len() > 1 { batch.len() } else { 0 };
            let ports = core::slice::from_raw_parts_mut(cpu.cast(), count);
            let program = preparation.record_dense(
                rounds.model, &forward, last_rows, self.compiler.registry,
                &slot, &upload, &self.compiler.storage, sampled, ports,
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
            self.bind_target_step(program, slot, copies, batch, id, output, sampled)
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
        batch: &'a [Work],
        id: modelos_core::model::program::StepId,
        output: &'a [UnsafeCell<i64>],
        sampled: bool,
    ) -> Result<modelos_core::model::program::ProgramStep<'a>> {
        let preparation = self.compiler.stable_preparation;
        let step_layout = crate::activation::preparation::StepStorage::new::<()>(1)?;
        let (step_area, step_cpu) = unsafe { preparation.step_storage(&slot) }?;
        let bound = unsafe {
            preparation.bind_program(program, slot, copies, &self.compiler.storage, &[])
        }
        .map_err(stage(7))?;

        let output = &output[..batch.len()];
        let assignments = self.compiler.inputs.assignments();
        let submission = unsafe { bound.submission(self.compiler.mappings) }.map_err(stage(8))?;
        let serial = id.get();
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
        if let Err(error) = self.device.prepare(submission) {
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
                id,
                nodes,
                batch,
                (),
                sampled.then_some(output),
            )
        } {
            Ok(step) => step,
            Err((error, _, bound, _)) => {
                self.device.clear_prepared()?;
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

    pub(crate) fn retire(
        &mut self,
        proof: modelos_core::model::program::CompletedStep<'_>,
        out: &mut [u32],
    ) -> Result<()> {
        if matches!(self.retained, Some(RetainedRound::Mtp(_))) { return self.retire_mtp(proof, out); }
        let Some(RetainedRound::Target { sampled, output }) = self.retained.as_ref() else { return Err(Error::State); };
        let (sampled, output) = (*sampled, *output);
        let (step_id, step_batch) = (proof.id(), proof.batch());
        let publish = proof.succeeded();
        let validation = if !publish {
            Err(Error::State)
        } else if sampled {
            validate_cells(output, self.compiler.model.facts().vocab)
        } else {
            Ok(())
        };
        // GDN mutates its committed row in place. Append-only KV abort cannot
        // roll that row back. Keep the same Program/writer/pins for recovery;
        // do not expose the preceding Version or let a new round reuse it.
        // A withdrawn preparation accepted no Op and changed no GDN bytes.
        if self.compiler.model.hybrid() && proof.was_accepted() && validation.is_err() {
            self.in_place_failed = true;
            return Err(Error::Engine);
        }
        let state = if validation.is_ok() {
            unsafe { self.compiler.inputs.commit_work(&proof, step_batch, &[]) }
        } else {
            self.compiler.inputs.assignments().iter()
                .for_each(|a| unsafe { a.reservation().release_writer_after_fence() });
            Ok(())
        };
        // An unknown publication/abort failure retains the actual Program,
        // immutable Step and all pins for recovery; it cannot become idle.
        if let Err(error) = state {
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            modelos_core::log::note(
                b"ROLE_NATIVE_RETIRE commit_failed serial=",
                &[(b"", step_id), (b" code=", error as u64)],
            );
            if self.compiler.model.hybrid() {
                self.in_place_failed = true;
            }
            return Err(error);
        }
        let result = validation.map(|()| {
            if sampled {
                read_cells(output, out);
            } else {
                out.fill(0);
            }
        });
        self.device.clear_prepared()?;
        self.retained = None;
        unsafe { self.compiler.inputs.clear_assignments() };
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
    pub(crate) fn is_idle(&self) -> bool {
        self.retained.is_none()
            && !self.in_place_failed
            && self.device.in_flight() == 0
            && !self.device.channel().in_flight()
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
