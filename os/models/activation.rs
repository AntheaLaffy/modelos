// SPDX-License-Identifier: MIT
//! Image-selected model activation ports. Native Images currently carry the
//! Qwen tensor schema with native or paged program backends; Graph/Flash has a
//! distinct schema and must supply a complete binding before it can join here.
//! Selection uses the checked Image ABI and tensor contract, never its name,
//! disk ordinal, a captured address or a compiled model configuration.
use super::{
    qwen3::execution::Binding,
    qwen3::{self, execution as qwen},
};
use crate::{
    gpu::{
        channel::Channel,
        checkpoint::MappedRange,
        execution::Flight,
        page_tables::Mapping,
        program::{StagingLayout, Storage},
    },
    image::{modules::Registry, Header, NativeBinding, NativeDirectory},
    memory::state::kv::ReservationSource,
    ActivationStep, Error, Result,
};
use core::{alloc::Layout, cell::UnsafeCell};

/// Architecture semantics over the same admitted and mapped Image.
/// This value owns no allocation and grants no device readiness.
pub enum Model<'a> {
    Qwen3(qwen3::Model<'a>),
}
impl<'a> Model<'a> {
    /// Admit the supported Native schema and its actual backend tag.
    pub fn validate_native(directory: &NativeDirectory<'_>) -> Result<()> {
        if !matches!(directory.metadata().family, 0 | 1) {
            return Err(Error::Invalid);
        }
        qwen3::validate(directory).map_err(|_| Error::Invalid)
    }
    /// Bind only the original Image tensor mappings, after their real fences.
    pub fn bind(binding: NativeBinding<'a>) -> Result<Self> {
        Self::validate_native(binding.directory())?;
        qwen3::Model::bind(binding)
            .map(Self::Qwen3)
            .map_err(|_| Error::Invalid)
    }
    pub fn facts(&self) -> Header {
        match self {
            Self::Qwen3(m) => m.facts(),
        }
    }
    /// Match original uploaded modules to this Image's semantic source records.
    pub fn validate_registry(&self, registry: Registry<'_>) -> crate::gpu::Result<()> {
        match self {
            Self::Qwen3(m) => m.validate_registry(registry),
        }
    }
    /// Request extents from the common Image owner; reserve no Request or KV.
    pub fn state_layout(&self) -> Result<StateLayout> {
        match self {
            Self::Qwen3(m) => {
                let s = qwen::activation::StateLayout::for_model(m)?;
                Ok(StateLayout {
                    kv_tokens: s.kv_tokens,
                    kv_stride: s.kv_stride,
                    kv_bytes: s.kv_bytes,
                    input_bytes: s.input_bytes,
                    metadata_bytes: s.metadata_bytes,
                    page_tokens: s.page_tokens,
                })
            }
        }
    }
    pub fn execution_layout(&self, registry: Registry<'_>) -> Result<ExecutionLayout> {
        match self {
            Self::Qwen3(m) => match m.facts().family {
                0 => qwen::activation::ExecutionLayout::for_model(m, registry)
                    .map(ExecutionLayout::Qwen3),
                1 => qwen::paged_rounds::ExecutionLayout::for_model(m, registry)
                    .map(ExecutionLayout::Qwen3Paged),
                _ => Err(Error::Invalid),
            },
        }
    }
    /// Bind private owned prompts/Version reservations to the same pool broker.
    /// # Safety
    /// `words` is the actual exclusive coherent alias of `range` after its MMU
    /// fence; the owner retains it and the source through all accepted readers.
    pub unsafe fn initialize_inputs(
        &self,
        range: MappedRange<'a>,
        words: &'a mut [u64],
        source: &'a mut dyn ReservationSource,
    ) -> Result<Inputs<'a>> {
        match self {
            Self::Qwen3(m) => {
                let f = m.facts();
                qwen::Inputs::after_mapping(range, words, f.sequence, f.batch as usize, source)
                    .map(Inputs::Qwen3)
            }
        }
    }
    /// Bind the original model serializer to the actual coherent input frame.
    /// # Safety
    /// `cpu` aliases exactly `range`; all mappings have real MMU fences and
    /// remain pinned/exclusive through every accepted Step and recovery.
    pub unsafe fn initialize_metadata(
        &self,
        range: MappedRange<'a>,
        cpu: &'a [UnsafeCell<u8>],
        pool: &'a Mapping,
    ) -> Result<Metadata<'a>> {
        match self {
            Self::Qwen3(m) => match m.facts().family {
                0 => qwen::NativeInputs::after_mapping(range, cpu, pool).map(Metadata::Qwen3),
                1 => {
                    if cpu.as_ptr() as usize % core::mem::align_of::<u64>() != 0
                        || cpu.len() % 8 != 0
                    {
                        return Err(Error::Invalid);
                    }
                    let words = core::slice::from_raw_parts_mut(
                        cpu.as_ptr().cast::<u64>().cast_mut(),
                        cpu.len() / 8,
                    );
                    let f = m.facts();
                    qwen::PagedInputs::after_mapping_capacity(
                        range,
                        words,
                        f.rows,
                        f.batch,
                        f.layers as usize,
                        pool,
                    )
                    .map(Metadata::Qwen3Paged)
                }
                _ => Err(Error::Invalid),
            },
        }
    }
    /// Bind real coherent output cells, without reading or publishing them.
    /// # Safety
    /// `cpu` is the exact exclusive coherent range; retain its Object through
    /// actual sampled-write completion and canonical Commit/readback.
    pub unsafe fn initialize_output(
        &self,
        range: MappedRange<'a>,
        cpu: &'a [UnsafeCell<i64>],
    ) -> Result<Output<'a>> {
        match self {
            Self::Qwen3(_) => qwen::Readback::after_mapping(range, cpu).map(Output::Qwen3),
        }
    }
    /// Deliver the same actual channel, compiler inputs and complete Step proof.
    /// # Safety
    /// All code/weights/state/private command aliases are initialized, fenced
    /// and retained under Binding::after_activation's original contract.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bind_execution(
        &'a self,
        activation: &dyn ActivationStep,
        channel: Channel<'a>,
        queue_id: u32,
        flights: &'a mut [Flight],
        registry: Registry<'a>,
        storage: Storage<'a>,
        mappings: &'a [&'a Mapping],
        output: Output<'a>,
        inputs: Inputs<'a>,
    ) -> core::result::Result<Binding<'a>, (Error, Channel<'a>)> {
        match (self, output, inputs) {
            (Self::Qwen3(m), Output::Qwen3(o), Inputs::Qwen3(i)) => {
                qwen::Binding::after_activation(
                    activation, channel, queue_id, flights, m, registry, storage, mappings, o, i,
                )
            }
        }
    }
}
/// State extent requests only. Image applies its device granule rounding.
#[derive(Clone, Copy)]
pub struct StateLayout {
    pub kv_tokens: u32,
    pub kv_stride: u64,
    pub kv_bytes: u64,
    pub input_bytes: usize,
    pub metadata_bytes: u64,
    pub page_tokens: u32,
}
/// Private architecture-owned prompt/Version views in the Image's charged arena.
pub enum Inputs<'a> {
    Qwen3(qwen::Inputs<'a>),
}
/// Model serializer views over the same original coherent input storage.
pub enum Metadata<'a> {
    Qwen3(qwen::NativeInputs<'a>),
    Qwen3Paged(qwen::PagedInputs<'a>),
}
/// Original sampled-output cells, retained until whole-Step Commit/readback.
pub enum Output<'a> {
    Qwen3(qwen::Readback<'a>),
}
/// Model argument ABI, device scratch and descriptor/push capacity requirements.
#[derive(Clone, Copy)]
pub enum ExecutionLayout {
    Qwen3(qwen::activation::ExecutionLayout),
    Qwen3Paged(qwen::paged_rounds::ExecutionLayout),
}
impl ExecutionLayout {
    pub fn staging(&self) -> StagingLayout {
        match self {
            Self::Qwen3(p) => p.staging,
            Self::Qwen3Paged(p) => p.staging,
        }
    }
    pub fn frame(&self) -> Layout {
        match self {
            Self::Qwen3(p) => p.frame,
            Self::Qwen3Paged(p) => p.frame,
        }
    }
    pub fn workspace_bytes(&self) -> u64 {
        match self {
            Self::Qwen3(p) => p.workspace_bytes,
            Self::Qwen3Paged(p) => p.workspace_bytes,
        }
    }
    /// Initialize only model arguments in the owner's original charged frame.
    /// # Safety
    /// Same exact pinned CPU alias/MMU/exclusion contract as the model's
    /// ExecutionLayout::initialize. This is neither an allocator nor a fence.
    pub unsafe fn initialize<'a>(
        &self,
        model: &Model<'_>,
        frame: &'a mut [u8],
        kv: MappedRange<'a>,
        stride: u64,
    ) -> Result<Arguments<'a>> {
        match (self, model) {
            (Self::Qwen3(p), Model::Qwen3(m)) => {
                p.initialize(m, frame, kv, stride).map(Arguments::Qwen3)
            }
            (Self::Qwen3Paged(p), Model::Qwen3(m)) => p
                .initialize(m, frame, kv, stride)
                .map(Arguments::Qwen3Paged),
        }
    }
}
/// Pinned live argument views, changed only by the existing idle model owner.
pub enum Arguments<'a> {
    Qwen3(qwen::activation::Arguments<'a>),
    Qwen3Paged(qwen::paged_rounds::Arguments<'a>),
}
impl<'a> Arguments<'a> {
    /// Attach real mapped scratch and the original metadata serializer.
    /// # Safety
    /// No accepted reader exists; all original operand Objects/mappings and
    /// CPU records stay live/exclusive through round drainage and recovery.
    pub unsafe fn rounds(
        self,
        model: &'a Model<'a>,
        registry: Registry<'a>,
        scratch: MappedRange<'a>,
        metadata: &'a Metadata<'a>,
        kv_slots: u32,
        compute_units: u32,
    ) -> Result<Automatic<'a>> {
        match (self, model, metadata) {
            (Self::Qwen3(a), Model::Qwen3(m), Metadata::Qwen3(i)) => {
                let slot = a.runtime;
                a.rounds(m, registry, scratch, i, kv_slots, compute_units)
                    .map(|r| Automatic {
                        kind: AutomaticKind::Native(r),
                        slot,
                    })
            }
            (Self::Qwen3Paged(a), Model::Qwen3(m), Metadata::Qwen3Paged(i)) => {
                let slot = a.runtime;
                a.rounds(m, scratch, i, compute_units).map(|r| Automatic {
                    kind: AutomaticKind::Paged(r),
                    slot,
                })
            }
            _ => Err(Error::Invalid),
        }
    }
}
/// One model's initialized live-data provider plus its exact retained runtime slot.
pub struct Automatic<'a> {
    kind: AutomaticKind<'a>,
    slot: *mut Option<qwen::RuntimeSlot<'a>>,
}
enum AutomaticKind<'a> {
    Native(qwen::NativeRounds<'a>),
    Paged(qwen::PagedRounds<'a>),
}
impl<'a> Binding<'a> {
    /// Attach live data and transfer the original binding into the charged slot.
    /// The returned OS handle never moves its model/device/compiler backing.
    /// Failure returns the same retained binding, so recovery owns the channel.
    pub fn with_automatic(
        self,
        arguments: Automatic<'a>,
    ) -> core::result::Result<
        crate::model::runtime::Binding<'a>,
        (Error, crate::model::runtime::Binding<'a>),
    > {
        let result = match arguments.kind {
            AutomaticKind::Native(a) => self.with_native_rounds(a),
            AutomaticKind::Paged(a) => self.with_paged_rounds(a),
        };
        let (binding, error) = match result {
            Ok(b) => (b, None),
            Err((e, b)) => (b, Some(e)),
        };
        // Arguments is linear and was created only from a fresh private frame.
        // No accepted reader exists. Its original activation owner retains the
        // frame, and all maps/operands, for the complete returned handle borrow.
        let slot: &'a mut Option<qwen::RuntimeSlot<'a>> = unsafe { &mut *arguments.slot };
        debug_assert!(slot.is_none());
        *slot = Some(qwen::RuntimeSlot::new(binding));
        let retained = slot
            .as_mut()
            .unwrap()
            .binding()
            .expect("initial runtime binding");
        match error {
            None => Ok(retained),
            Some(e) => Err((e, retained)),
        }
    }
}
