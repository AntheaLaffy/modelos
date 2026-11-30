// SPDX-License-Identifier: MIT
//! Hybrid architecture ports in the Image owner's charged frames. The native
//! Qwen compiler/runtime owns execution, reservations and Commit for both.
use super::{
    binding::{self, Layer},
    image::Schema,
    metadata,
    rounds::Rounds,
    sampling, state, workspace, Model,
};
use crate::qwen3::execution::preparation::ProgramPreparation;
use crate::qwen3::execution::{Binding, Inputs, InputsLayout, Readback, RuntimeSlot};
use core::{
    alloc::Layout,
    cell::UnsafeCell,
    mem::{align_of, size_of},
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{channel::Channel, execution::Flight, page_tables::Mapping, program::Storage},
    image::{modules::Registry, Header, NativeBinding, NativeDirectory},
    memory::ReservationSource,
    model::{self as port},
    ActivationStep, Error, Result,
};
fn invalid(_: modelos_core::gpu::Error) -> Error {
    Error::Invalid
}

struct Context<'a> {
    model: UnsafeCell<Option<Model<'a>>>,
    facts: Header,
    state_contract: port::StateContract,
    architecture: [u8; super::arch::GRAPH_BYTES],
    architecture_bytes: usize,
    inputs: UnsafeCell<Option<Inputs<'a>>>,
    metadata: UnsafeCell<Option<Metadata<'a>>>,
    port: UnsafeCell<Option<metadata::Port<'a>>>,
    output: UnsafeCell<Option<Readback<'a>>>,
    arguments: UnsafeCell<Option<Arguments<'a>>>,
    preparation: UnsafeCell<Option<ProgramPreparation<'a>>>,
    mtp_worker: crate::qwen3::execution::mtp::MtpWorker<'a>,
    // Stable COPY backing outside both the movable compiler and its cache.
    execution_backing: UnsafeCell<Option<[MappedRange<'a>; 3]>>,
}

const fn hybrid_state_contract(has_mtp: bool) -> port::StateContract {
    port::StateContract {
        recurrent: port::HistoryWrites::InPlace,
        draft: if has_mtp {
            port::HistoryWrites::Shadowed
        } else {
            port::HistoryWrites::Absent
        },
    }
}
pub(crate) fn native_layout(d: &NativeDirectory<'_>) -> Result<Layout> {
    let bytes = d
        .tensor_inline_named(b"modelos.qwen3_5")
        .map_err(|_| Error::Invalid)?
        .ok_or(Error::Invalid)?;
    let schema = Schema::parse(bytes, *d).map_err(invalid)?;
    binding::validate(&schema).map_err(invalid)?;
    schema.compiled().map_err(invalid)?;
    Ok(Layout::new::<Context<'static>>())
}

pub(crate) unsafe fn bind_native<'a>(
    binding: NativeBinding<'a>,
    storage: &'a mut [u8],
) -> Result<&'a dyn port::Model<'a>> {
    let l = native_layout(binding.directory())?;
    if storage.len() != l.size() || storage.as_ptr() as usize % l.align() != 0 {
        return Err(Error::Invalid);
    }
    let model = Model::bind_inline(binding).map_err(invalid)?;
    let facts = model.facts();
    let state_contract = hybrid_state_contract(model.schema().mtp().map_err(invalid)?.is_some());
    let layout = workspace::Layout::for_rows(model.schema(), 1).map_err(invalid)?;
    let mut architecture = [0; super::arch::GRAPH_BYTES];
    let architecture_bytes =
        super::arch::round(&model, &layout, true, &mut architecture).map_err(|_| Error::Invalid)?;
    let ptr = storage.as_mut_ptr().cast::<Context<'a>>();
    ptr.write(Context {
        model: UnsafeCell::new(Some(model)),
        facts,
        state_contract,
        architecture,
        architecture_bytes,
        inputs: UnsafeCell::new(None),
        metadata: UnsafeCell::new(None),
        port: UnsafeCell::new(None),
        output: UnsafeCell::new(None),
        arguments: UnsafeCell::new(None),
        preparation: UnsafeCell::new(None),
        mtp_worker: crate::qwen3::execution::mtp::MtpWorker::new(),
        execution_backing: UnsafeCell::new(None),
    });
    Ok(&*ptr)
}
#[derive(Clone, Copy)]
struct Frame {
    layout: Layout,
    layers: usize,
    runtime: usize,
    count: usize,
}
impl Frame {
    fn for_model(m: &Model<'_>) -> Result<Self> {
        let count = m.facts().layers as usize;
        let layers = 0;
        let end = count
            .checked_mul(size_of::<Layer<'_>>())
            .ok_or(Error::Capacity)?;
        let runtime = end
            .checked_add(align_of::<Option<RuntimeSlot<'_>>>() - 1)
            .ok_or(Error::Capacity)?
            & !(align_of::<Option<RuntimeSlot<'_>>>() - 1);
        let bytes = runtime
            .checked_add(size_of::<Option<RuntimeSlot<'_>>>())
            .ok_or(Error::Capacity)?;
        let layout = Layout::from_size_align(
            bytes,
            align_of::<Layer<'_>>().max(align_of::<Option<RuntimeSlot<'_>>>()),
        )
        .map_err(|_| Error::Capacity)?;
        Ok(Self {
            layout,
            layers,
            runtime,
            count,
        })
    }
    unsafe fn initialize<'a>(
        &self,
        m: &Model<'a>,
        frame: &'a mut [u8],
        kv: MappedRange<'a>,
        stride: u64,
    ) -> Result<Arguments<'a>> {
        let row = state::Layout::for_tokens(m.schema(), 1)
            .map_err(invalid)?
            .kv_row_bytes();
        // Owner-selected tokens are encoded by the model's FP8 plane stride.
        // This checkpoint's 1024-byte KV row already satisfies plane alignment.
        if stride % row != 0 || stride / row <= 1 || stride / row > u32::MAX as u64 {
            return Err(Error::Invalid);
        }
        let state =
            state::Layout::for_tokens(m.schema(), (stride / row - 1) as u32).map_err(invalid)?;
        if frame.len() != self.layout.size()
            || frame.as_ptr() as usize % self.layout.align() != 0
            || state.kv_plane_bytes() != stride
            || kv.bytes() < state.bytes()
            || kv.address() != kv.mapping().virtual_address()
        {
            return Err(Error::Invalid);
        }
        for i in 0..self.count {
            m.layer(i as u32).map_err(invalid)?;
        }
        let layers = frame.as_mut_ptr().add(self.layers).cast::<Layer<'a>>();
        for i in 0..self.count {
            layers.add(i).write(m.layer(i as u32).map_err(invalid)?);
        }
        let runtime = frame
            .as_mut_ptr()
            .add(self.runtime)
            .cast::<Option<RuntimeSlot<'a>>>();
        runtime.write(None);
        Ok(Arguments {
            layers: core::slice::from_raw_parts(layers, self.count),
            runtime,
            state: kv,
            tokens: state.kv_tokens(),
        })
    }
}
struct Arguments<'a> {
    layers: &'a [Layer<'a>],
    runtime: *mut Option<RuntimeSlot<'a>>,
    state: MappedRange<'a>,
    tokens: u32,
}
struct Metadata<'a> {
    source: MappedRange<'a>,
    cpu: &'a [UnsafeCell<u8>],
    destination: MappedRange<'a>,
    kv: MappedRange<'a>,
}
impl<'a> Context<'a> {
    fn live(&self) -> Result<&Model<'a>> {
        unsafe { (&*self.model.get()).as_ref().ok_or(Error::State) }
    }
}
impl<'a> port::Model<'a> for Context<'a> {
    fn facts(&self) -> Header {
        self.facts
    }
    fn state_contract(&self) -> port::StateContract {
        self.state_contract
    }
    fn execution_graph(
        &self,
        shape: modelos_core::model::graph::ShapeClassId,
    ) -> modelos_core::gpu::Result<modelos_core::model::ModelGraphBinding<'_>> {
        let graph =
            modelos_core::model::graph::Graph::parse(&self.architecture[..self.architecture_bytes])
                .and_then(|graph| {
                    graph.with_shape_classes(
                        super::arch::hybrid_shapes(matches!(
                            self.state_contract.draft,
                            port::HistoryWrites::Shadowed
                        )),
                        super::arch::HYBRID_GRAPH_VERSION,
                        super::arch::HYBRID_VOCABULARY_ABI,
                    )
                })
                .map_err(|_| modelos_core::gpu::Error::Invalid)?;
        modelos_core::model::ModelGraphBinding::new(graph, shape)
    }
    fn validate_registry(&self, r: Registry<'_>) -> modelos_core::gpu::Result<()> {
        self.live()
            .map_err(|_| modelos_core::gpu::Error::Invalid)?
            .validate_registry(r)
    }
    fn state_layout(&self) -> Result<port::StateLayout> {
        // Speculative recurrent columns are fixed for every Request lease.
        // Start positional KV at one prompt Step; the existing owner grows
        // the pool from actual Request demand, up to the Image's ceiling.
        // The Image ceiling and all B16 state leases remain available.
        let tokens = if self.live()?.schema().mtp().map_err(invalid)?.is_some() {
            self.facts.sequence.min(self.facts.rows)
        } else {
            self.facts.kv_slots.saturating_sub(1)
        };
        self.state_layout_for_tokens(tokens)
    }
    fn state_layout_for_tokens(&self, tokens: u32) -> Result<port::StateLayout> {
        let m = self.live()?;
        let f = m.facts();
        let tokens = tokens.min(f.kv_slots.saturating_sub(1));
        let s = state::Layout::for_tokens(m.schema(), tokens).map_err(invalid)?;
        Ok(port::StateLayout {
            kv_tokens: s.kv_tokens(),
            kv_stride: s.kv_plane_bytes(),
            kv_bytes: s.bytes(),
            input_bytes: InputsLayout::new(f.sequence, f.batch as usize)?.bytes,
            metadata_bytes: metadata::Layout::for_model(m.schema(), tokens)
                .map_err(invalid)?
                .bytes(),
            page_tokens: 1,
        })
    }
    fn execution_layout(&self, r: Registry<'_>) -> Result<port::ExecutionLayout> {
        let m = self.live()?;
        Ok(port::ExecutionLayout {
            staging: m.staging_layout(r).map_err(invalid)?,
            frame: Frame::for_model(m)?.layout,
            workspace_bytes: workspace::Layout::maximum(m.schema())
                .map_err(invalid)?
                .bytes(),
        })
    }
    fn preparation_layout(
        &self,
        shape: modelos_core::model::graph::ShapeClassId,
        registry: Registry<'_>,
        state: port::StateLayout,
        _: u32,
    ) -> Result<Option<port::PreparationLayout>> {
        if !super::arch::hybrid_shapes(true)
            .iter()
            .any(|class| class.id == shape)
            || !matches!(self.state_contract.draft, port::HistoryWrites::Shadowed)
        {
            return Ok(None);
        }
        let copies = 2 * state::Layout::for_tokens(self.live()?.schema(), 1)
            .map_err(invalid)?
            .layer_counts()[0] as usize
            + 2;
        let extra = crate::qwen3::execution::preparation::StepStorage::new(
            1 + 2 * self.facts.batch as usize,
            4 * self.facts.batch as usize,
            copies,
        )?
        .bytes as u64;
        let mut layout = crate::qwen3::execution::activation::preparation_layout(
            self.live()?
                .mtp_program_staging_layout(registry)
                .map_err(invalid)?,
            state.metadata_bytes,
            self.facts.batch * 3,
            extra,
        )?;
        layout.worker_copy_max = copies;
        Ok(Some(layout))
    }
    fn preparation_layout_before_code(
        &self,
        shape: modelos_core::model::graph::ShapeClassId,
        state: port::StateLayout,
        bank: usize,
        _: u32,
    ) -> Result<Option<port::PreparationLayout>> {
        if !super::arch::hybrid_shapes(true)
            .iter()
            .any(|class| class.id == shape)
            || !matches!(self.state_contract.draft, port::HistoryWrites::Shadowed)
        {
            return Ok(None);
        }
        let copies = 2 * state::Layout::for_tokens(self.live()?.schema(), 1)
            .map_err(invalid)?
            .layer_counts()[0] as usize
            + 2;
        let extra = crate::qwen3::execution::preparation::StepStorage::new(
            1 + 2 * self.facts.batch as usize,
            4 * self.facts.batch as usize,
            copies,
        )?
        .bytes as u64;
        let mut layout = crate::qwen3::execution::activation::preparation_layout(
            self.live()?
                .mtp_program_staging_layout_for_bank(bank)
                .map_err(invalid)?,
            state.metadata_bytes,
            self.facts.batch * 3,
            extra,
        )?;
        layout.worker_copy_max = copies;
        Ok(Some(layout))
    }
    fn eager_preparation_shape(&self) -> Option<modelos_core::model::graph::ShapeClassId> {
        matches!(self.state_contract.draft, port::HistoryWrites::Shadowed)
            .then_some(super::arch::HYBRID_DECODE_CLASS)
    }
    unsafe fn initialize_inputs(
        &self,
        range: MappedRange<'a>,
        words: &'a mut [u64],
        source: &'a mut dyn ReservationSource,
    ) -> Result<()> {
        if (*self.inputs.get()).is_some() {
            return Err(Error::State);
        }
        *self.inputs.get() = Some(Inputs::after_mapping(
            range,
            words,
            self.facts.sequence,
            self.facts.batch as usize,
            source,
        )?);
        Ok(())
    }
    unsafe fn initialize_metadata(
        &self,
        source: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        destination: MappedRange<'a>,
        kv: MappedRange<'a>,
    ) -> Result<()> {
        if (*self.metadata.get()).is_some() {
            return Err(Error::State);
        }
        // Resources bind these aliases before Acceptance initializes arguments.
        // Keep the exact original views; construct the serializer only once
        // the model's actual owner-selected stride supplies its token count.
        *self.metadata.get() = Some(Metadata {
            source,
            cpu,
            destination,
            kv,
        });
        Ok(())
    }
    unsafe fn initialize_output(
        &self,
        range: MappedRange<'a>,
        cpu: &'a [UnsafeCell<i64>],
    ) -> Result<()> {
        if (*self.output.get()).is_some() {
            return Err(Error::State);
        }
        *self.output.get() = Some(Readback::after_mapping(range, cpu)?);
        Ok(())
    }
    unsafe fn initialize_arguments(
        &self,
        r: Registry<'a>,
        frame: &'a mut [u8],
        kv: MappedRange<'a>,
        stride: u64,
    ) -> Result<()> {
        if (*self.arguments.get()).is_some() {
            return Err(Error::State);
        }
        let m = self.live()?;
        m.validate_registry(r).map_err(invalid)?;
        *self.arguments.get() = Some(Frame::for_model(m)?.initialize(m, frame, kv, stride)?);
        Ok(())
    }
    unsafe fn retire(&self) {
        *self.preparation.get() = None;
        *self.execution_backing.get() = None;
        *self.arguments.get() = None;
        *self.inputs.get() = None;
        *self.port.get() = None;
        *self.metadata.get() = None;
        *self.output.get() = None;
        *self.model.get() = None;
    }
    unsafe fn initialize_program_preparation(
        &self,
        owner: u64,
        binding: modelos_core::model::PreparationBinding<'a>,
    ) -> Result<()> {
        let retained = &mut *self.preparation.get();
        if retained.is_some() {
            return Err(Error::State);
        }
        *retained = Some(ProgramPreparation::new(owner, binding)?);
        Ok(())
    }
    unsafe fn bind_execution(
        &'a self,
        activation: &dyn ActivationStep,
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        scratch: MappedRange<'a>,
        kv_slots: u32,
        compute_units: u32,
    ) -> core::result::Result<port::Binding<'a>, port::BindFailure<'a>> {
        use port::BindFailure;
        let prepared = (|| {
            let m = self.live()?;
            let args = (&mut *self.arguments.get()).take().ok_or(Error::State)?;
            if args.tokens.checked_add(1) != Some(kv_slots) {
                return Err(Error::Invalid);
            }
            let metadata = (&*self.metadata.get()).as_ref().ok_or(Error::State)?;
            if (*self.port.get()).is_some() {
                return Err(Error::State);
            }
            let l = metadata::Layout::for_model(m.schema(), args.tokens).map_err(invalid)?;
            *self.port.get() = Some(
                metadata::Port::after_mapping(
                    l,
                    metadata.source,
                    metadata.cpu,
                    metadata.destination,
                    metadata.kv,
                )
                .map_err(invalid)?,
            );
            let metadata = (&*self.port.get()).as_ref().unwrap();
            // One 512-thread CTA per SM is the sampler's scheduling budget,
            // as in the existing native path, not a physical device limit.
            let rounds = Rounds::after_mapping(
                m,
                args.layers,
                scratch,
                args.state,
                metadata,
                kv_slots,
                sampling::Device {
                    compute_units,
                    max_threads_per_sm: 512,
                },
            )
            .map_err(invalid)?;
            let inputs = (&mut *self.inputs.get()).take().ok_or(Error::State)?;
            let output = (&mut *self.output.get()).take().ok_or(Error::State)?;
            Ok((m, rounds, args.runtime, inputs, output))
        })();
        let (m, rounds, runtime, inputs, output) = match prepared {
            Ok(p) => p,
            Err(e) => return Err(BindFailure::Channel(e, channel)),
        };
        let preparation = (&*self.preparation.get()).as_ref();
        if matches!(self.state_contract.draft, port::HistoryWrites::Shadowed)
            && preparation.is_none()
        {
            return Err(BindFailure::Channel(Error::State, channel));
        }
        *self.execution_backing.get() = Some([scratch, rounds.state, rounds.metadata.source()]);
        let backing = (&*self.execution_backing.get())
            .as_ref()
            .expect("initialized execution backing");
        let binding = Binding::after_hybrid_activation(
            activation,
            channel,
            queue_id,
            flights,
            m,
            rounds,
            registry,
            storage,
            mappings,
            output,
            inputs,
            preparation,
            backing,
        )
        .map_err(|(e, c)| BindFailure::Channel(e, c))?;
        // This is the SAME runtime slot type and owner path used by Qwen.
        let slot = &mut *runtime;
        debug_assert!(slot.is_none());
        *slot = Some(RuntimeSlot::new(binding));
        if matches!(self.state_contract.draft, port::HistoryWrites::Shadowed) {
            let worker = &self.mtp_worker;
            let cpu = match worker.bind(self.facts.vocab) {
                Ok(cpu) => cpu,
                Err(error) => {
                    return Err(BindFailure::Binding(
                        error,
                        slot.as_mut().unwrap().binding().expect("retained binding"),
                    ))
                }
            };
            slot.as_mut().unwrap().attach_mtp_worker(worker, cpu);
            // Publish only after the returned Binding owns the device and
            // worker reference. Even wake refusal keeps that same Binding.
            if let Err(error) = worker.publish() {
                return Err(BindFailure::Binding(
                    error,
                    slot.as_mut().unwrap().binding().expect("retained binding"),
                ));
            }
        }
        let retained = slot
            .as_mut()
            .unwrap()
            .binding()
            .expect("initial retained runtime");
        Ok(retained)
    }
}

#[cfg(test)]
mod state_contract_tests {
    use modelos_core::model::{HistoryWrites, StateContract};

    #[test]
    fn hybrid_qwen_separates_in_place_recurrence_from_shadowed_drafts() {
        assert_eq!(
            super::hybrid_state_contract(false),
            StateContract {
                recurrent: HistoryWrites::InPlace,
                draft: HistoryWrites::Absent,
            }
        );
        assert_eq!(
            super::hybrid_state_contract(true),
            StateContract {
                recurrent: HistoryWrites::InPlace,
                draft: HistoryWrites::Shadowed,
            }
        );
    }
}
