// SPDX-License-Identifier: MIT
//! Model-independent compiler/device ports. Bindings borrow retained model
//! storage; the engine owns scheduling, its Step and completion publication.
use super::program::{PreparedProgramStep, StepId};
use crate::{
    gpu::execution::{GpuDevice, Key},
    memory::Region,
    memory::SchemaWorkspace,
    memory::Version,
    resources::Status,
    step::Node,
    ActivationStep, Error, Image, Phase, Result, Work,
};
use core::{any::TypeId, marker::PhantomData, ptr::NonNull};

/// An Image's parsed architecture and one shape the producer declared in it.
/// Stage operands remain the original Graph declarations. Instance Mapping,
/// channels, cache entries and prepared Steps belong to the execution owner.
#[derive(Clone, Copy)]
pub struct ModelGraphBinding<'a> {
    graph: super::graph::Graph<'a>,
    shape: super::graph::ShapeClass<'a>,
}

impl<'a> ModelGraphBinding<'a> {
    pub fn new(
        graph: super::graph::Graph<'a>,
        class: super::graph::ShapeClassId,
    ) -> crate::gpu::Result<Self> {
        let shape = graph
            .shape_class(class)
            .map_err(|_| crate::gpu::Error::Unsupported)?;
        Ok(Self { graph, shape })
    }

    pub fn graph(&self) -> &super::graph::Graph<'a> {
        &self.graph
    }

    pub fn shape(&self) -> super::graph::ShapeClass<'a> {
        self.shape
    }
}

/// Which backing a history writer can touch during the Step. The writer
/// still needs the corresponding runtime lease and actual completion proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistoryWrites {
    Absent,
    /// The original committed byte ranges stay intact until promotion.
    Shadowed,
    /// An accepted failure may leave live bytes changed. Isolation persists
    /// until a restore Step proves their recovery.
    InPlace,
}

/// Image declaration of its state groups. A versioned model writes append-only
/// attention KV and describes recurrent and draft history independently.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StateContract {
    #[default]
    Legacy,
    Versioned {
        recurrent: HistoryWrites,
        draft: HistoryWrites,
    },
}
/// What a model reads from a finished Step, independent of its node budget.
///
/// A round's node count is the model's business: a native round is one
/// dispatch, a graph round is every Op its stages emit. Retire therefore
/// sees this view rather than a `Step<'_, 1>`, so a model's signature does
/// not have to pin the owner's const parameter.
pub trait DrainedStep {
    fn step_id(&self) -> u64;
    fn batch(&self) -> &[Work];
    fn is_drained(&self) -> bool;
    fn status(&self) -> Status;
}
/// Read-only owner view of the current round. A completed node has its actual
/// Device ticket collected; another node may still own live device readers.
/// This view neither posts work nor lets a runtime reclaim those readers.
pub trait RoundStep: DrainedStep {
    /// Global indices of the descriptors still retained in this Step.
    fn node_range(&self) -> core::ops::Range<usize>;
    /// Refuse pending, in-flight or reclaimed descriptors. Success describes
    /// a collected Op; check the Step's status before discovering more work.
    fn completed_node(&self, index: u16) -> Result<Node<'_>>;
}
impl<const N: usize, const B: usize> DrainedStep for crate::Step<'_, N, B> {
    fn step_id(&self) -> u64 {
        self.id()
    }
    fn batch(&self) -> &[Work] {
        self.batch()
    }
    fn is_drained(&self) -> bool {
        self.is_drained()
    }
    fn status(&self) -> Status {
        self.status()
    }
}

/// A model-owned immutable argument schema. Its data contains borrowed
/// operands, never an allocated Step, transport or executable callback.
pub trait RoundSchema: 'static {
    type Data<'a>: Copy + 'a;
}
/// A borrowed typed round, erased only while crossing the OS interface.
/// The schema's associated type and invariant operand lifetime make a matching
/// projection exact. The model copies its ordinary argument value on queue.
#[derive(Clone, Copy)]
pub struct Round<'r, 'a> {
    schema: TypeId,
    data: NonNull<()>,
    _borrow: PhantomData<&'r ()>,
    _operands: PhantomData<fn(&'a ()) -> &'a ()>,
}
impl<'r, 'a: 'r> Round<'r, 'a> {
    /// Borrow a schema's actual data without allocation or lifetime extension.
    pub fn borrow<S: RoundSchema>(data: &'r S::Data<'a>) -> Self {
        Self {
            schema: TypeId::of::<S>(),
            data: NonNull::from(data).cast(),
            _borrow: PhantomData,
            _operands: PhantomData,
        }
    }
    /// Refuse another architecture/schema without reading its payload.
    pub fn get<S: RoundSchema>(&self) -> Option<&'r S::Data<'a>> {
        if self.schema != TypeId::of::<S>() {
            return None;
        }
        // Only borrow<S> constructs these private fields. S fixes Data, and
        // the invariant 'a forbids changing its contained reference lifetimes.
        Some(unsafe { self.data.cast::<S::Data<'a>>().as_ref() })
    }
}
/// Prepared command counts, not an execution or timing receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramInfo {
    pub key: Key,
    pub kernels: u32,
    pub roots: u32,
    pub copies: u32,
    /// The same compiler retained an unchanged, actually drained encoding.
    /// Work/input publication and the device's final fence are still fresh.
    pub encoding_reused: bool,
}

/// The next part of a routing-dependent Step. Nodes are copied from the
/// caller's buffer. `sealed` says the round has no more work to discover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundStage {
    pub nodes: usize,
    pub sealed: bool,
}
impl RoundStage {
    /// The owner will call again on a later pass (for example after a fill).
    pub const PENDING: Self = Self {
        nodes: 0,
        sealed: false,
    };
    pub const COMPLETE: Self = Self {
        nodes: 0,
        sealed: true,
    };
}

/// The caller's state-copy intent. Restore carries the exact saved Version;
/// it does not publish it or grant a data/mapping fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateCopy {
    /// Freeze the current committed input prefix for SAVE.
    Save,
    /// Select this many already committed append inputs; models that cannot
    /// project an earlier prefix refuse it rather than replaying in this port.
    SavePrefix(u32),
    /// Project a fresh private destination for this saved consumed Version.
    Restore(Version),
}
/// Model-derived snapshot metadata over one retained private reservation.
/// The Engine owns buffers, transfers and publication through its real Step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointLayout {
    /// Exact consumed-input Version to retain through the transfer.
    pub version: Version,
    /// Producing state that must remain frozen through SAVE drainage. For a
    /// selected append prefix this differs from the saved consumed position.
    pub frozen: Version,
    /// Opaque model schema bytes supplied to Memory Snapshot.
    pub schema_bytes: usize,
    /// Caller-owned region/map workspace and payload geometry.
    pub space: SchemaWorkspace,
}

/// Model-owned compiler state over the existing GPU device. Every method is
/// called by the same engine owner; implementations provide no polling loop.
/// Failure retains original code, data, channel and compiler storage.
pub trait Runtime<'a> {
    /// Exact completed activation identity retained with this binding.
    fn activation_id(&self) -> u64;
    /// Validate the real Image; refusal retains the original binding unchanged.
    fn load(&mut self, image: &Image) -> Result<()>;
    /// Recover the original idle binding after later admission refusal.
    fn retain_binding(&mut self, activation_id: u64);
    /// Actual OS/runlist queue ID of this model's retained Channel.
    fn queue_id(&self) -> u32;
    /// The same original device used for all submission and completion.
    fn device_mut(&mut self) -> &mut GpuDevice<'a, 'a>;
    /// The round's devices: the GPU one and, for a model whose rounds carry
    /// CPU Ops (Flash's per-layer walks), the CPU device over the worker
    /// rings it was given at activation. A round's Step posts to both and
    /// polls both.
    fn devices_mut(&mut self) -> (&mut GpuDevice<'a, 'a>, Option<&mut dyn crate::Device>) {
        (self.device_mut(), None)
    }
    /// Owner-pass work a round in flight depends on (Flash's missed Expert
    /// blobs, read from the weight source disk while its walk waits), run
    /// once a pass before the round's devices are posted and polled.
    /// The owner calls before posting this pass. The view exposes collected
    /// source completions even while compute is live, so separately backed
    /// dependent work can be prepared without rebuilding that compute Program.
    /// Cancelled/failed Steps still need their already accepted I/O serviced;
    /// their status does not authorize discovering or posting new work.
    /// The output slice is the owner's available descriptor capacity. Return
    /// only initialized nodes, without sealing the round. A zero-length slice
    /// still calls the existing I/O service while live readers hold capacity.
    fn service(&mut self, _step: &dyn RoundStep, _nodes: &mut [Node<'static>]) -> Result<usize> {
        Ok(0)
    }
    /// # Safety
    /// Arguments refer to this model's initialized retained operands. No target
    /// changes or retires before all accepted readers drain, including failure.
    unsafe fn queue(&mut self, round: Round<'_, 'a>) -> Result<()>;
    /// Check the retained Image, dimensions, identity and input envelope.
    fn validate_image(&self, image: &Image) -> Result<()>;
    /// Reserve private prompt/Version/KV ownership in the existing broker.
    fn reserve(&mut self, work: Work, prompt: &[u32], budget: u32) -> Result<()>;
    /// Prompt tokens a just reserved Request's state already holds (a kept
    /// conversation it resumed); the engine starts the Request past them.
    fn resumed(&self, work: Work) -> u32 {
        let _ = work;
        0
    }
    /// Read the reserve-owned prompt, never the scheduler's reusable buffer.
    fn prompt(&self, work: Work) -> Result<&[u32]>;
    /// Token sequence retained with committed model state, including consumed
    /// generated inputs. Models exposing only their prompt keep that default.
    /// A sampled token that has not been consumed is absent from this sequence.
    fn consumed(&self, work: Work) -> Result<&[u32]> {
        self.prompt(work)
    }
    /// Retire a drained request's original prompt and KV ownership.
    fn release(&mut self, work: Work) -> Result<()>;
    /// Bound current Work to actual input phase, causal prefix and quantum.
    fn normalize(&self, batch: &mut [Work], quantum: u32) -> Result<()>;
    /// What this model's rounds hold, as data the `batch` hook plans each
    /// Step from (`policy::Shape`, `policy::step_plan`).
    fn shape(&self) -> crate::engine::policy::Shape {
        crate::engine::policy::Shape::OPEN
    }
    /// The round the `batch` hook planned for the next Step; a model with
    /// one kind of round ignores it.
    fn plan_round(&mut self, _round: crate::engine::policy::StepRound) {}
    /// The placement table the Instance's policy writes, for a model that
    /// owns a cache. A model with no cache ignores it.
    fn set_placement(&mut self, _table: crate::engine::policy::Placement) {}
    /// The Image-declared Join dictionaries. Policy hooks may publish through
    /// this borrowed port between Steps; models without Joins expose none.
    fn join_policy(&self) -> Option<super::join::Bank<'_>> {
        None
    }
    /// Current per-key source facts for a between-Step policy, without
    /// acquiring/pinning a source or reading the current routed keys.
    fn join_source(&self, _layer: u32, _key: u32) -> Result<super::join::Eligibility> {
        Err(Error::Invalid)
    }
    /// Model-declared physical state view for a complete sampled GPU span.
    /// A returned view borrows this runtime's retained selected-bank binding;
    /// it is not a live page-map, initialized-data or sampling-epoch receipt.
    fn access_view(
        &self,
        _address: u64,
        _bytes: u64,
    ) -> Result<Option<crate::memory::access::StateView<'_>>> {
        Ok(None)
    }
    /// Model-charged per-view observations, read between Steps. Counts are
    /// inputs only and retain their original version/epoch identities.
    fn state_counts(&self) -> Option<crate::memory::access::StateCounters<'_>> {
        None
    }
    /// What the model's placement mechanism counted, read by the placement
    /// policy between Steps (`policy::PlacementState::observe`).
    fn placement_counters(&self) -> Option<crate::engine::policy::Counters> {
        None
    }
    /// The adaptive tier's swap table the placement policy writes.
    fn swap_table(&self) -> Option<&dyn crate::engine::policy::SwapTable> {
        None
    }
    /// The draft table the draft policy reads and writes between Steps.
    fn draft_table(&mut self) -> Option<&mut dyn crate::engine::policy::DraftTable> {
        None
    }
    /// Preferred consumed prefix for a cache split, not a validity limit on
    /// existing Snapshots. None leaves the ordinary prompt budget intact.
    fn preferred_prefix_tokens(&self, _position: u32, maximum: u32) -> Result<Option<u32>> {
        Ok(Some(maximum))
    }
    /// Whether this model can compose mixed prefill/decode work.
    fn mixed(&self) -> bool;
    /// Prepare one retained Program and its declared peers with the owner's StepId.
    /// `None` leaves the binding idle and selects the ordinary `prepare` path.
    /// On success the returned Step owns the Program, its submission
    /// dependencies and the charged slot. Only the engine launches or polls
    /// it. The model keeps its Work/readback/state owners through `retire`,
    /// which receives the actual drainage proof before the ticket is retired.
    fn prepare_program_step(
        &mut self,
        _phase: Phase,
        _batch: &'a [Work],
        _id: StepId,
    ) -> Result<Option<PreparedProgramStep<'a>>> {
        Ok(None)
    }
    /// Prepare the round's initial original Programs for immutable
    /// retained Work, into the caller's buffer, and return how many nodes it
    /// filled. A native round is one node; a graph round is every Op its
    /// stages emit. The buffer is sized from the model's own `staging`.
    /// Unless `round_open` says otherwise, these nodes are the whole Step.
    /// Zero nodes represent an already computed result: the closed empty
    /// Step retires normally without posting work to a device.
    fn prepare(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize>;
    /// Whether the just-prepared round has more stages to discover from
    /// its results. Ordinary complete prepared graphs use the default.
    fn round_open(&self) -> bool {
        false
    }
    /// Continue the same Step after every node currently appended completed
    /// successfully. The owner alone calls this, once per pass, with no device
    /// readers left in flight. The runtime may rebuild its drained Program,
    /// append nodes or seal the round; it never posts or polls a device here.
    /// `completed` is the next global node index, so dependencies name nodes
    /// in this same Step. Fully fenced descriptor prefixes may be reclaimed;
    /// their ticket indices remain distinct. Mappings and producer flags remain retained until
    /// the whole Step drains, also when this method fails.
    fn continue_round(
        &mut self,
        _serial: u64,
        _completed: usize,
        _nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        Ok(RoundStage::COMPLETE)
    }
    /// Complete readback and Commit, or abort after real Step drainage.
    fn retire(&mut self, step: &dyn DrainedStep, out: &mut [u32], publish: bool) -> Result<()>;
    /// # Safety
    /// The original known-input span and whole Step's data/MMU fences match
    /// this exact private KV reservation; metadata alone supplies no restore.
    unsafe fn restore(
        &self,
        work: Work,
        version: &Version,
        step: &dyn ActivationStep,
    ) -> Result<()>;
    /// Observe the canonical private consumed-input Version.
    fn version(&self, work: Work) -> Result<Version>;
    /// Query model-owned state projection without allocating or granting a
    /// cache hit. None means this binding supplies no snapshot codec.
    fn checkpoint_layout(&self, _work: Work, _copy: StateCopy) -> Result<Option<CheckpointLayout>> {
        Ok(None)
    }
    /// Project the exact saved/target state into caller-charged metadata.
    /// The caller keeps this Work, every Mapping and the producing Step frozen
    /// through transfer drainage; this method performs no copy or Commit.
    fn checkpoint(
        &self,
        _work: Work,
        _copy: StateCopy,
        _schema: &mut [u8],
        _regions: &mut [Region],
    ) -> Result<CheckpointLayout> {
        Err(Error::State)
    }

    /// Counts for the current prepared Program, not elapsed device time.
    fn info(&self) -> Option<ProgramInfo>;
    /// Read the current retained private command bytes.
    fn descriptors(&self) -> Option<&[u8]>;
    /// Detach the original idle device and all compiler operand views. Refusal
    /// retains the same runtime. The Image owner still owns backing/mappings.
    fn detach(&mut self) -> Result<crate::Channel<'a>>;
    /// True only when no current Program or accepted reader needs drainage.
    fn is_idle(&self) -> bool;
}
/// Exclusive reference to an initialized retained model binding. This handle
/// moves on admission/refusal; its model-owned storage never moves with it.
pub struct Binding<'a> {
    port: &'a mut dyn Runtime<'a>,
}
impl<'a> Binding<'a> {
    /// The caller retains the model-owned Runtime and all its original backing
    /// for this entire borrow. This constructor does not grant Image readiness.
    pub fn after_retention(port: &'a mut dyn Runtime<'a>) -> Result<Self> {
        if port.activation_id() == 0 {
            return Err(Error::Invalid);
        }
        Ok(Self { port })
    }
    /// The retained model's policy bank; publication requires the Bank's
    /// exclusive between-Step contract and retains the same model backing.
    pub fn join_policy(&self) -> Option<super::join::Bank<'_>> {
        self.port.join_policy()
    }
    pub fn join_source(&self, layer: u32, key: u32) -> Result<super::join::Eligibility> {
        self.port.join_source(layer, key)
    }
    pub fn state_counts(&self) -> Option<crate::memory::access::StateCounters<'_>> {
        self.port.state_counts()
    }
    pub(crate) fn activation_id(&self) -> u64 {
        self.port.activation_id()
    }
    pub(crate) fn load(self, image: &Image) -> core::result::Result<Native<'a>, (Error, Self)> {
        match self.port.load(image) {
            Ok(()) => Ok(Native { port: self.port }),
            Err(e) => Err((e, self)),
        }
    }
}
/// The same exclusive model reference after successful Image admission.
pub(crate) struct Native<'a> {
    port: &'a mut dyn Runtime<'a>,
}
impl<'a> Native<'a> {
    pub(crate) fn activation_id(&self) -> u64 {
        self.port.activation_id()
    }
    pub(crate) fn detach(self) -> core::result::Result<crate::Channel<'a>, (Error, Self)> {
        match self.port.detach() {
            Ok(channel) => Ok(channel),
            Err(error) => Err((error, self)),
        }
    }
    pub(crate) fn queue_id(&self) -> u32 {
        self.port.queue_id()
    }
    pub(crate) fn into_binding(self, activation_id: u64) -> Binding<'a> {
        self.port.retain_binding(activation_id);
        Binding { port: self.port }
    }
    pub(crate) fn device_mut(&mut self) -> &mut GpuDevice<'a, 'a> {
        self.port.device_mut()
    }
    pub(crate) fn devices_mut(
        &mut self,
    ) -> (&mut GpuDevice<'a, 'a>, Option<&mut dyn crate::Device>) {
        self.port.devices_mut()
    }
    pub(crate) fn service(
        &mut self,
        step: &dyn RoundStep,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        self.port.service(step, nodes)
    }
    pub(crate) unsafe fn queue(&mut self, round: Round<'_, 'a>) -> Result<()> {
        self.port.queue(round)
    }
    pub(crate) fn validate_image(&self, image: &Image) -> Result<()> {
        self.port.validate_image(image)
    }
    pub(crate) fn reserve(&mut self, w: Work, p: &[u32], b: u32) -> Result<()> {
        self.port.reserve(w, p, b)
    }
    pub(crate) fn resumed(&self, w: Work) -> u32 {
        self.port.resumed(w)
    }
    pub(crate) fn prompt(&self, w: Work) -> Result<&[u32]> {
        self.port.prompt(w)
    }
    pub(crate) fn consumed(&self, w: Work) -> Result<&[u32]> {
        self.port.consumed(w)
    }
    pub(crate) fn release(&mut self, w: Work) -> Result<()> {
        self.port.release(w)
    }
    pub(crate) fn normalize(&self, b: &mut [Work], q: u32) -> Result<()> {
        self.port.normalize(b, q)
    }
    pub(crate) fn shape(&self) -> crate::engine::policy::Shape {
        self.port.shape()
    }
    pub(crate) fn plan_round(&mut self, round: crate::engine::policy::StepRound) {
        self.port.plan_round(round)
    }
    pub(crate) fn set_placement(&mut self, table: crate::engine::policy::Placement) {
        self.port.set_placement(table)
    }
    /// The same retained model's Join bank for the owner's policy adapter.
    /// Publication still requires the Bank's exclusive between-Step contract.
    pub(crate) fn join_policy(&self) -> Option<super::join::Bank<'_>> {
        self.port.join_policy()
    }
    pub(crate) fn join_source(&self, layer: u32, key: u32) -> Result<super::join::Eligibility> {
        self.port.join_source(layer, key)
    }
    pub(crate) fn access_view(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<Option<crate::memory::access::StateView<'_>>> {
        self.port.access_view(address, bytes)
    }
    pub(crate) fn state_counts(&self) -> Option<crate::memory::access::StateCounters<'_>> {
        self.port.state_counts()
    }
    pub(crate) fn placement_counters(&self) -> Option<crate::engine::policy::Counters> {
        self.port.placement_counters()
    }
    pub(crate) fn swap_table(&self) -> Option<&dyn crate::engine::policy::SwapTable> {
        self.port.swap_table()
    }
    pub(crate) fn draft_table(&mut self) -> Option<&mut dyn crate::engine::policy::DraftTable> {
        self.port.draft_table()
    }
    pub(crate) fn preferred_prefix_tokens(
        &self,
        position: u32,
        maximum: u32,
    ) -> Result<Option<u32>> {
        self.port.preferred_prefix_tokens(position, maximum)
    }
    pub(crate) fn mixed(&self) -> bool {
        self.port.mixed()
    }
    pub(crate) fn prepare_program_step(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        id: StepId,
    ) -> Result<Option<PreparedProgramStep<'a>>> {
        self.port.prepare_program_step(phase, batch, id)
    }
    pub(crate) fn prepare(
        &mut self,
        p: Phase,
        b: &'a [Work],
        s: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        self.port.prepare(p, b, s, nodes)
    }
    pub(crate) fn round_open(&self) -> bool {
        self.port.round_open()
    }
    pub(crate) fn continue_round(
        &mut self,
        serial: u64,
        completed: usize,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        self.port.continue_round(serial, completed, nodes)
    }
    pub(crate) fn retire(&mut self, s: &dyn DrainedStep, o: &mut [u32], p: bool) -> Result<()> {
        self.port.retire(s, o, p)
    }
    pub(crate) unsafe fn restore(
        &self,
        w: Work,
        v: &Version,
        s: &dyn ActivationStep,
    ) -> Result<()> {
        self.port.restore(w, v, s)
    }
    pub(crate) fn version(&self, w: Work) -> Result<Version> {
        self.port.version(w)
    }
    pub(crate) fn checkpoint_layout(
        &self,
        w: Work,
        copy: StateCopy,
    ) -> Result<Option<CheckpointLayout>> {
        self.port.checkpoint_layout(w, copy)
    }
    pub(crate) fn checkpoint(
        &self,
        w: Work,
        copy: StateCopy,
        schema: &mut [u8],
        regions: &mut [Region],
    ) -> Result<CheckpointLayout> {
        self.port.checkpoint(w, copy, schema, regions)
    }

    pub(crate) fn info(&self) -> Option<ProgramInfo> {
        self.port.info()
    }
    pub(crate) fn descriptors(&self) -> Option<&[u8]> {
        self.port.descriptors()
    }
    pub(crate) fn is_idle(&self) -> bool {
        self.port.is_idle()
    }
}
#[cfg(test)]
mod serving_contract_tests {
    use super::*;
    use crate::model::graph::{Graph, Operand, PassShape, ShapeClass, ShapeClassId, Writer};

    #[test]
    fn model_graph_binding_uses_the_images_declared_shapes_and_operand_roles() {
        let mut writer = Writer::<0, 0, 1, 16>::new([]);
        let operand = Operand {
            kind: Operand::STATE,
            index: 2,
        };
        writer.stage("test", 0, 0, 0, 0, 0, &[operand]).unwrap();
        let mut bytes = [0; 256];
        let len = writer.finish(&mut bytes).unwrap();
        let graph = Graph::parse(&bytes[..len]).unwrap();
        let id = ShapeClassId(4);
        assert!(matches!(
            ModelGraphBinding::new(graph, id),
            Err(crate::gpu::Error::Unsupported)
        ));
        let pass = PassShape {
            id: 0,
            rows: 16,
            segments: 1,
        };
        let shapes = [ShapeClass {
            id,
            passes: &[pass],
        }];
        let graph = graph.with_shape_classes(&shapes).unwrap();
        let binding = ModelGraphBinding::new(graph, id).unwrap();
        assert_eq!(binding.shape(), shapes[0]);
        assert_eq!(binding.graph().stage(0).unwrap().operands[0], operand);
        assert!(matches!(
            ModelGraphBinding::new(graph, ShapeClassId(5)),
            Err(crate::gpu::Error::Unsupported)
        ));
    }
}
